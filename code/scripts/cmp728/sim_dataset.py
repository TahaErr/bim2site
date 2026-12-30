"""CMP 728: pose sampling and pose-matched generation of the three simulator arms (protocol D7; CONTRACTS v2
'Simulator outputs').

For every sample index i in 0..N-1 one camera pose, storey and stage map is drawn from the sample's own stream
numpy.random.default_rng([20261128, i]); the same pose is then rendered by scripts/cmp728/sim_render.py in the arms
plain, appearance and clutter.

Outputs (under --out-root, default work/out/cmp728/sim)
-------------------------------------------------------
<arm>/img/<sample_id>.jpg   576 x 768 crops; JPEG 90 for plain, the sampled quality U{60..95} for the other arms
poses.csv                   one row per sample (contract columns, then extras, see POSE_COLS)
<arm>/manifest.csv          one row per sample (contract columns incl. sha256, then extras, see MANIFEST_COLS)
dataset.json                counts, statistics, sha256 of the three manifests and of poses.csv, provenance (sha256
                            of this script, sim_render.py, croprule.py, site_geom.py, syn_render.py and the geometry
                            inputs)
run_config.json             what a resumed run must match (N, seed, split rule, view rule, code hashes, versions)
shards/w<k>.jsonl           per-worker log of finished samples (one JSON record per line; resumability)
runs.jsonl                  one timing entry per run() that generated samples (decision 13)
run.lock                    present only while a run is active (decision 12)
Progress log: work/out/cmp728/logs/sim_dataset.log for the default root, otherwise <out-root>/logs/sim_dataset.log.

CLI
---
python -B scripts/cmp728/sim_dataset.py --view-rule {p0,none} [--n 30000] [--workers 14]
                                        [--out-root work/out/cmp728/sim] [--contact-sheets] [--smoke]
--view-rule is required unless --smoke (decision 10).
--smoke = --n 300 --out-root work/out/cmp728/dev/sim_smoke, prints the smoke statistics, re-renders 3 samples in the
main process to check that the images are bit-identical, recomputes every row's stage map from its stream
(sim_render.sample_stages(target, label, ...) right after the storey draws) and checks its stage_map_hash and the
neighbour share (about 0.6, also per element), and writes the contact sheets
work/out/cmp728/dev/sim_smoke_<arm>.jpg (36 random samples, label in the corner).

Public API
----------
sample_id(i) -> str                                     's%05d'
split_of(n) -> list[str]                                'train' / 'val' per index (D7 10 % hold-out)
sample_pose(i) -> dict                                  the accepted pose of sample i (+ scene objects for rendering)
render_sample(i, split, out_root) -> dict               renders and writes the three arms; returns the shard record
run(n, workers, out_root, log_path) -> dict             parallel, resumable generation + merge
merge(out_root, n) -> dict                              shards -> poses.csv, manifests, dataset.json (atomic)
contact_sheet(out_root, arm, ids, dest) -> str          6 x 6 sheet of the given samples

Decisions (the spec is followed exactly where it speaks; every point below is where it is silent)
------------------------------------------------------------------------------------------------
 1. Stream layout of sample i (rng = default_rng([20261128, i])), in this order: (a) storey = sim_render.sample_storey
    (beam soffit U(2.35, 2.90), slab soffit + U(0.40, 0.50), slab above with p 0.6); (b) the neighbour-stage draws
    of all 51 elements = sim_render.sample_stages(...) (two draws per element; p 0.6 the target's stage, else one of
    the two others with equal probability, which is sim_render's reading of D7's "otherwise random"); (c) pose tries.
    The storey and the stage draws are made ONCE, before the tries, so that a failed try redraws only the camera and
    the target. Reason: if they were redrawn per try, the acceptance test (visibility >= 0.5) would bias them (a
    low beam soffit or formwork neighbours occlude more), and slab_above would no longer be exactly p 0.6 and
    independent of the class. The stream state before (b) is saved; (b) is drawn once only to move the stream past
    its 102 draws (the pose tries start after it whatever the target becomes); for every try that reaches the
    visibility check the stage map is recomputed as sim_render.sample_stages(target, class, <saved state>), so the
    map is exactly the documented construction for the chosen target (fixed after review: the first version drew
    the map with the first key 'C78' as target and only overrode the real target's entry, which left C78 in the
    class's stage in every sample). The smoke checks every row's stage_map_hash against this construction.
 2. One pose try draws, in order: the camera (x, y) uniformly on the free slab by rejection from the slab's bounding
    box (inside site_geom.slab_outline('Kat_2'), outside every site_geom.openings() polygon, distance >= 0.4 m from
    the union of the 51 element footprints and the 4 core walls; position rejections are counted separately in
    'position_draws'); the target uniformly among the elements whose CENTRE lies 1.5-9 m from the camera (centre
    distance, as sim_render.sample_camera uses); yaw = bearing to the target centre + U(-35, 35) deg, wrapped to
    (-pi, pi]; cam_h U(1.30, 1.55); pitch N(3, 3) deg clipped [-6, 12]; roll N(0, 1.5) deg clipped +-5. Then the
    P0 window (sim_render.crop_window), then the real-frame view rule (decision 10; --view-rule p0, the default),
    then sim_render.build_prisms(arm 'plain') from the stream (it draws two child seeds), then the BIM-only
    visibility = sim_render.visibility(...) at the default 576 x 768 (the static scene with the stage geometry and
    no clutter; exactly render_crop's static_vis_frac). The try fails when no element lies at 1.5-9 m, the window is
    None, the view rule fails, or the visibility is < 0.5 (counted per reason in fail_*); the next try continues in
    the same stream. pose_tries counts the tries made (1 = first accepted). More than MAX_POSE_TRIES is an error.
 3. Pose matching: the stream state just before the accepted try's build_prisms is saved; every arm builds its scene
    from a generator restored to that state, so the stage geometry (and for appearance and clutter the palettes,
    lights, textures, background, photometric settings and JPEG quality) are identical across arms (sim_render
    decision 6). The plain scene of the pose check is reused for the plain render (render_crop does not read rng
    in the plain arm). Each arm's out['static_vis_frac'] is asserted equal to the pose check's value.
 4. Validation split: within each class (i mod 3) the floor(n_c / 10) indices with the smallest
    sha256('cmp728-sim-split-v1:<i>') are 'val', the rest 'train'. That is exactly 10 % per class for N = 30,000
    (1,000 per class), the same for every arm, and a function of i and N only.
 5. sample_id = 's%05d' % i. The img column is the path relative to the project root with forward slashes.
 6. Extra columns are appended after the contract columns (consumers read by name): poses.csv adds index,
    pose_tries, position_draws, target_dist_m, yaw_offset_deg, bim_vis_frac, bim_solo_px, fail_no_target,
    fail_window, fail_view_rule, fail_vis, grey_share, box_w_px, edge_margin_px; the manifests add
    static_vis_frac, solo_px, vis_px, jpeg_q. psi is in radians (code convention, CONTRACTS 'Frames'); the 'seed'
    column holds 20261128 and the stream is default_rng([seed, index]). Floats are written with repr (exact).
 7. Parallelism: --workers processes (spawn) pull chunks of CHUNK indices from a queue; each sets numba / BLAS /
    OpenCV to one thread and warms the numba cache (one tiny render per arm) before its first sample; the parent
    warms the cache first, so the workers only load it. The parent feeds the queue on demand (PREFETCH chunks per
    worker at the start, one more per finished chunk, then one None sentinel per worker), so the pipe never holds a
    backlog; the task queue's feeder thread is also cancel_join_thread()'ed, so a parent that stops on an error,
    a dead worker or Ctrl+C exits instead of hanging on undelivered chunks (unfinished samples are redone on
    resume). A worker whose 'exit' message was lost but that ended with exit code 0 is counted as exited. A sample's
    three images are written atomically before its record is appended (and fsync'ed) to the worker's shard log.
    Images do not depend on the worker or the order (every sample has its own stream).
 8. Resume safety: run_config.json records N, the seed, the split rule, the view rule, the sha256 of this script and
    of every input of sim_render.provenance(), and the library versions (Python, numpy, numba, OpenCV, shapely,
    scipy: they determine the image bytes); a resume with a different value is refused (use a fresh --out-root).
    A resumed run treats a sample as finished only if its shard record exists (a torn last line is ignored) AND its
    three images at <out_root>/<arm>/img/<id>.jpg exist with the recorded sha256 (checked before 'todo' is
    computed); any other sample is re-rendered (the new record is identical, which read_shards accepts). The
    images themselves are not fsync'ed (90k fsyncs cost time); this check is what makes a crash between image and
    record safe.
11. Orphan workers: a worker polls the task queue with a 2 s timeout and checks, also before each sample, that its
    parent process is alive; if the parent is gone it stops (its finished records stay in the shard) and drops its
    unsent result messages (results.cancel_join_thread()) so that it can exit.
12. One run per root: run() holds <out_root>/run.lock (created with O_CREAT | O_EXCL) for its whole duration, holding
    the PIDs of the parent and of its workers; it is removed in a finally block. A lock left by a killed run is
    taken over only if none of its PIDs is alive (Windows: OpenProcess / GetExitCodeProcess; os.kill(pid, 0) is not
    used because on Windows signal 0 is CTRL_C_EVENT); otherwise the run is refused.
13. Timing: every run() that generated samples appends one entry (samples, wall time, throughput, CPU s per sample,
    workers, start time) to <out_root>/runs.jsonl; dataset.json 'timing' is the list of all entries, so a resume or
    a re-check of a finished root (todo = 0, which still re-verifies and re-merges) keeps the earlier timings.
 9. The contact sheets use 36 samples drawn by default_rng(20261129) without replacement, the same samples for every
    arm; thumbnails 144 x 192 with 'id label v=vis' (and 'c=tries' in the clutter arm) in the top-left corner.
10. Real-frame view rule (ADDED after looking at the first smoke contact sheets; --view-rule none restores the D7
    conditions alone). THIS IS A DEVIATION FROM D7 that protocol.md does not yet declare (protocol rule 5 / D12:
    a design change must be appended before the simulator set is frozen). Therefore a full run (not --smoke) has
    NO default: --view-rule p0 or --view-rule none must be given explicitly, so that the choice is made by whoever
    amends (or does not amend) the protocol; --smoke defaults to p0. With only D7's conditions, 16 % of the 300 smoke poses gave crops that the real pipeline can
    never produce: 10 % had more than 60 % grey padding (a near shear wall: the P0 window is 3 x its mid width, so
    up to 94 % of the crop was grey with the frame a thin band), and others had the target cut by the frame's side
    or top/bottom edge (yaw offsets near +-35 deg at 1.5-3 m) or narrower than 80 px. Every real test crop is a
    views.json row, which passed the PhD's P0 view rule (protocol D4), so such sim crops would be a framing
    difference between the domains, which D6 sets out to remove. The rule applied is that rule's geometric part,
    values copied from acc3_blind2.P2 and p0_pool.P: all 8 footprint corners at z 0.20 / 3.20 m >= 0.3 m in front
    of the camera; mid-height silhouette width >= 80 px; >= 50 % of each side edge's 12 height samples inside the
    image rows; both side edges >= 64 px inside the left/right border; grey share of the window <= 0.60. Not
    applied: free_span (replaced by D7's own visibility >= 0.5), front coverage (map points; P0 did not apply it
    either), sharpness (a real-camera property), the 12 m distance cap (D7's 9 m is stricter). It is checked before
    build_prisms, so it costs no render. Effect over 3,000 poses: 1.35 tries per sample, all 51 targets drawn,
    grey share max 0.60, slab_above share per class 0.59-0.61.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import sys
import time

for _v in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one thread per worker process (decision 7)

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import croprule  # noqa: E402
import sim_render as S  # noqa: E402
import site_geom  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT_ROOT = os.path.join(ROOT, "work", "out", "cmp728", "sim")
DEFAULT_LOG = os.path.join(ROOT, "work", "out", "cmp728", "logs", "sim_dataset.log")
DEV = os.path.join(ROOT, "work", "out", "cmp728", "dev")
SEED = 20261128
CONTACT_SEED = 20261129
SPLIT_SALT = "cmp728-sim-split-v1:"
VAL_SHARE_DEN = 10                              # 1 in 10 per class
D_RANGE = (1.5, 9.0)
YAW_OFF_DEG = 35.0
CLEAR_CAM = 0.4                                 # camera to element / core wall footprints, m
CAM_H = (1.30, 1.55)
PITCH = (3.0, 3.0, -6.0, 12.0)                  # mean, sd, lo, hi (deg, + = nose down)
ROLL = (0.0, 1.5, -5.0, 5.0)
MAX_POSE_TRIES = 1000
VIEW_RULES = ("p0", "none")
# The real-frame view rule (decision 10): acc3_blind2.P2 geometry as used by the PhD's P0 route (p0_pool.P), values
# copied, not imported (frozen PhD code with heavy imports).
P0_MIN_DEPTH_M = 0.3            # every footprint corner at z 0.20 and 3.20 m >= 0.3 m in front of the camera
P0_MIN_BOX_W_PX = 80.0          # silhouette width at the middle height sample >= 80 px
P0_MIN_EDGE_ROWS_IN = 0.5       # >= half of each side edge's 12 height samples inside the image rows
P0_EDGE_MARGIN_PX = 64.0        # both side edges (their in-row samples) >= 64 px inside the left/right border
P0_GREY_MAX = 0.60              # P0-4 grey cap: share of the crop window outside the frame
MAX_POSITION_DRAWS = 100000
CHUNK = 4
PREFETCH = 2                                    # chunks queued per worker ahead of demand (decision 7)
STILL_ACTIVE = 259                              # Windows GetExitCodeProcess value of a running process
ARMS = S.ARMS
CLASSES = S.CLASSES

POSE_COLS = ["sample_id", "split", "target_key", "label", "stage_map_hash", "x", "y", "psi", "cam_h", "pitch_deg",
             "roll_deg", "beam_soffit", "slab_soffit", "slab_above", "x0", "y0", "x1", "y1", "seed",
             # extras (decision 6)
             "index", "pose_tries", "position_draws", "target_dist_m", "yaw_offset_deg", "bim_vis_frac",
             "bim_solo_px", "fail_no_target", "fail_window", "fail_view_rule", "fail_vis", "grey_share", "box_w_px",
             "edge_margin_px"]
MANIFEST_COLS = ["sample_id", "split", "label", "vis_frac", "occluded_by", "clutter_tries", "img", "sha256",
                 # extras (decision 6)
                 "static_vis_frac", "solo_px", "vis_px", "jpeg_q"]


# ---------------------------------------------------------------------------------------------- small helpers
def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _atomic_bytes(path: str, data: bytes) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _atomic_text(path: str, text: str) -> None:
    _atomic_bytes(path, text.encode("utf-8"))


def _rel(path: str) -> str:
    return os.path.relpath(os.path.abspath(path), ROOT).replace(os.sep, "/")


def sample_id(i: int) -> str:
    """'s%05d' (decision 5)."""
    return "s%05d" % int(i)


def provenance() -> dict:
    """sha256 of this script plus sim_render.provenance() (its code, the shared modules and the geometry inputs)."""
    p = {"scripts/cmp728/sim_dataset.py": _sha256_file(os.path.abspath(__file__))}
    p.update(S.provenance())
    return p


def versions() -> dict:
    """Library versions that determine the image bytes (decision 8)."""
    import cv2
    import numba
    import scipy
    import shapely
    return {"python": sys.version, "numpy": np.__version__, "numba": numba.__version__, "cv2": cv2.__version__,
            "shapely": shapely.__version__, "scipy": scipy.__version__}


# ---------------------------------------------------------------------------------------------- run lock
def _pid_alive(pid: int) -> bool:
    """True if a process with this PID exists (decision 12). Conservative: access denied counts as alive."""
    pid = int(pid)
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        h = k32.OpenProcess(0x1000, False, pid)            # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return ctypes.get_last_error() == 5             # ERROR_ACCESS_DENIED: exists, not ours
        try:
            code = wintypes.DWORD()
            ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
            return bool(ok) and code.value == STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _lock_path(out_root: str) -> str:
    return os.path.join(out_root, "run.lock")


def _acquire_lock(out_root: str) -> None:
    """Create <out_root>/run.lock exclusively (decision 12); take over a stale one whose PIDs are all dead."""
    path = _lock_path(out_root)
    body = json.dumps({"pid": os.getpid(), "workers": [], "started": time.strftime("%Y-%m-%d %H:%M:%S %z")})
    for attempt in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                old = json.load(open(path, encoding="utf-8"))
                pids = [int(old.get("pid", 0))] + [int(p) for p in old.get("workers", [])]
            except (OSError, ValueError):
                pids = []                                  # unreadable: a torn write of a killed run
            alive = [p for p in pids if _pid_alive(p)]
            if alive or attempt:
                raise SystemExit("%s exists and PIDs %s are alive: another run uses this root (delete the lock only "
                                 "if no run is active)" % (path, alive))
            os.remove(path)                                # stale lock of a killed run
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(body)
        return


def _update_lock(out_root: str, worker_pids: list) -> None:
    path = _lock_path(out_root)
    old = json.load(open(path, encoding="utf-8"))
    old["workers"] = [int(p) for p in worker_pids]
    _atomic_text(path, json.dumps(old))


def _release_lock(out_root: str) -> None:
    try:
        old = json.load(open(_lock_path(out_root), encoding="utf-8"))
        if int(old.get("pid", -1)) == os.getpid():
            os.remove(_lock_path(out_root))
    except (OSError, ValueError):
        pass


# ---------------------------------------------------------------------------------------------- image check
def verify_images(out_root: str, recs: dict, threads: int = 16) -> set:
    """Indices of recs whose three images at <out_root>/<arm>/img/<id>.jpg are missing or differ from the recorded
    sha256 (decision 8). Hashing runs in a thread pool (hashlib releases the GIL)."""
    from concurrent.futures import ThreadPoolExecutor

    def bad(item):
        i, r = item
        for arm in ARMS:
            p = os.path.join(out_root, arm, "img", sample_id(i) + ".jpg")
            try:
                if _sha256_file(p) != r["arms"][arm]["sha256"]:
                    return i
            except OSError:
                return i
        return None

    with ThreadPoolExecutor(max_workers=threads) as ex:
        return set(i for i in ex.map(bad, sorted(recs.items()), chunksize=64) if i is not None)


# ---------------------------------------------------------------------------------------------- split
def split_of(n: int) -> list:
    """'train' / 'val' for every index 0..n-1 (decision 4): per class (i mod 3) the floor(n_c / 10) indices with the
    smallest sha256(SPLIT_SALT + str(i)) are 'val'."""
    out = ["train"] * n
    for c in range(3):
        idx = list(range(c, n, 3))
        k = len(idx) // VAL_SHARE_DEN
        ranked = sorted(idx, key=lambda i: hashlib.sha256((SPLIT_SALT + str(i)).encode()).hexdigest())
        for i in ranked[:k]:
            out[i] = "val"
    return out


# ---------------------------------------------------------------------------------------------- geometry
_GEOM = None


def _geom() -> dict:
    """Free slab (prepared), obstacle union for the 0.4 m clearance, element keys and centres (sim_render's sorted
    key order) - built once per process."""
    global _GEOM
    if _GEOM is None:
        import shapely
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
        el = site_geom.elements()
        keys = sorted(el)
        if keys != list(S._site()["keys"]):
            raise RuntimeError("element key order differs from sim_render")
        outline = Polygon(site_geom.slab_outline(S.SIM_FLOOR))
        free = outline.difference(unary_union([Polygon(o) for o in site_geom.openings()]))
        obst = unary_union([Polygon(el[k]["corners"]) for k in keys] + [Polygon(w) for w in site_geom.core_walls()])
        shapely.prepare(free)
        shapely.prepare(obst)
        _GEOM = {"keys": keys, "centers": np.array([np.asarray(el[k]["center"], float) for k in keys]),
                 "corners": [np.asarray(el[k]["corners"], float) for k in keys],
                 "free": free, "obst": obst, "bounds": np.asarray(free.bounds, float)}
    return _GEOM


def _draw_position(rng) -> tuple:
    """Uniform (x, y) on the free slab with >= CLEAR_CAM clearance (decision 2); returns (xy, draws)."""
    import shapely
    from shapely.geometry import Point
    g = _geom()
    x0, y0, x1, y1 = g["bounds"]
    for k in range(1, MAX_POSITION_DRAWS + 1):
        xy = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
        P = Point(xy)
        if shapely.contains(g["free"], P) and not shapely.dwithin(g["obst"], P, CLEAR_CAM):
            return xy, k
    raise RuntimeError("no free camera position after %d draws" % MAX_POSITION_DRAWS)


def _wrap(a: float) -> float:
    """Angle wrapped to (-pi, pi]."""
    a = math.atan2(math.sin(a), math.cos(a))
    return math.pi if a == -math.pi else a


def _restore(state: dict):
    g = np.random.Generator(np.random.PCG64())
    g.bit_generator.state = state
    return g


def grey_share(win, W=croprule.FRAME_W, H=croprule.FRAME_H) -> float:
    """Share of the crop window outside the frame (p0_pool.window_grey_share)."""
    x0, y0, x1, y1 = win
    ix0, iy0, ix1, iy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    return 1.0 - (max(ix1 - ix0, 0) * max(iy1 - iy0, 0)) / float((x1 - x0) * (y1 - y0))


def view_rule(ti: int, cam: dict, win) -> tuple:
    """The PhD's real-frame view rule (decision 10) for target index ti: (passed, code, metrics). code is the first
    failed rule ('behind', 'narrow', 'cut_vertical', 'border', 'grey') or None. Order and semantics as
    acc3_blind2.box_eval (full=False) followed by the P0-4 grey cap: z samples linspace(0.20, 3.20, 12), the mid
    sample index 6, edges swapped so that left has the smaller u at mid height, u margin over the in-row samples.
    metrics = grey_share, box_w_px, edge_margin_px (computed for every pose, also under --view-rule none)."""
    g = _geom()
    K = g["corners"][ti]
    R = croprule.cam_matrix(cam["psi"], math.radians(cam["pitch_deg"]), math.radians(cam["roll_deg"]))
    O = np.array([cam["x"], cam["y"], cam["cam_h"]])
    z0, z1 = float(croprule.Z_LEVELS[0]), float(croprule.Z_LEVELS[-1])
    X8 = np.c_[np.vstack([K, K]), np.r_[np.full(4, z0), np.full(4, z1)]]
    met = {"box_w_px": float("nan"), "edge_margin_px": float("nan"), "grey_share": float(grey_share(win))}
    if (((X8 - O) @ R.T)[:, 2] < P0_MIN_DEPTH_M).any():
        return False, "behind", met
    L, Rr = croprule.silhouette_points(K, g["centers"][ti], O, R, croprule.Camera())
    m = len(croprule.Z_LEVELS) // 2
    if L[m, 0] > Rr[m, 0]:
        L, Rr = Rr, L
    met["box_w_px"] = float(np.linalg.norm(Rr[m] - L[m]))
    vins, um = [], []
    for E in (L, Rr):
        vin = (E[:, 1] >= 0) & (E[:, 1] <= croprule.FRAME_H - 1)
        vins.append(float(vin.mean()))
        uu = E[vin, 0] if vin.any() else E[:, 0]
        um.append(float(min(uu.min(), croprule.FRAME_W - 1 - uu.max())))
    met["edge_margin_px"] = min(um)
    if met["box_w_px"] < P0_MIN_BOX_W_PX:
        return False, "narrow", met
    if min(vins) < P0_MIN_EDGE_ROWS_IN:
        return False, "cut_vertical", met
    if met["edge_margin_px"] < P0_EDGE_MARGIN_PX:
        return False, "border", met
    if met["grey_share"] > P0_GREY_MAX:
        return False, "grey", met
    return True, None, met


# ---------------------------------------------------------------------------------------------- pose sampling
def sample_pose(i: int, rule: str = "p0") -> dict:
    """The accepted pose of sample i (decisions 1-3). Returns the pose fields (as written to poses.csv) and the
    objects the renderer needs: 'static' (make_static_scene), 'stages', 'camera', 'window', 'state' (the stream state
    before the accepted build_prisms) and 'plain_scene' (the plain-arm scene of the pose check)."""
    i = int(i)
    rng = np.random.default_rng([SEED, i])
    g = _geom()
    keys = g["keys"]
    label = CLASSES[i % 3]
    storey = S.sample_storey(rng)
    static = S.make_static_scene(storey)
    stage_state = rng.bit_generator.state                # neighbour draws once (decision 1): saved state, then
    S.sample_stages(keys[0], label, rng)                  # advance the stream past the 102 draws (map discarded)
    if rule not in VIEW_RULES:
        raise ValueError(rule)
    pos_draws = 0
    fails = {"no_target": 0, "window": 0, "view_rule": 0, "vis": 0}
    for t in range(1, MAX_POSE_TRIES + 1):
        xy, k = _draw_position(rng)
        pos_draws += k
        d = np.hypot(*(g["centers"] - xy).T)
        cand = np.flatnonzero((d >= D_RANGE[0]) & (d <= D_RANGE[1]))
        if len(cand) == 0:
            fails["no_target"] += 1                      # no target: redraw the pose
            continue
        ti = int(cand[int(rng.integers(0, len(cand)))])
        key = keys[ti]
        c = g["centers"][ti]
        off = float(rng.uniform(-YAW_OFF_DEG, YAW_OFF_DEG))
        psi = _wrap(math.atan2(c[1] - xy[1], c[0] - xy[0]) + math.radians(off))
        cam = {"x": float(xy[0]), "y": float(xy[1]), "psi": psi, "cam_h": float(rng.uniform(*CAM_H)),
               "pitch_deg": float(np.clip(rng.normal(PITCH[0], PITCH[1]), PITCH[2], PITCH[3])),
               "roll_deg": float(np.clip(rng.normal(ROLL[0], ROLL[1]), ROLL[2], ROLL[3]))}
        win = S.crop_window(key, cam)
        if win is None:
            fails["window"] += 1
            continue
        ok, code, met = view_rule(ti, cam, win)
        if rule == "p0" and not ok:
            fails["view_rule"] += 1
            continue
        stages = S.sample_stages(key, label, _restore(stage_state))   # exactly the documented map for this target
        state = rng.bit_generator.state
        scene = S.build_prisms(static, stages, "plain", rng, cam, key)
        v = S.visibility(scene, cam, win, key)
        if v["vis_frac"] < S.VIS_MIN:
            fails["vis"] += 1
            continue
        return {"index": i, "sample_id": sample_id(i), "label": label, "target_key": key, "camera": cam,
                "window": [int(x) for x in win], "storey": dict(storey), "stages": stages,
                "stage_map_hash": S.stage_map_hash(stages), "pose_tries": t, "position_draws": pos_draws,
                "target_dist_m": float(d[ti]), "yaw_offset_deg": off, "bim_vis_frac": float(v["vis_frac"]),
                "bim_solo_px": int(v["solo_px"]), "fails": fails, "view_metrics": met, "static": static, "state": state, "plain_scene": scene}
    raise RuntimeError("sample %d: no accepted pose in %d tries" % (i, MAX_POSE_TRIES))


def _pose_row(p: dict, split: str) -> dict:
    cam, st, w = p["camera"], p["storey"], p["window"]
    return {"sample_id": p["sample_id"], "split": split, "target_key": p["target_key"], "label": p["label"],
            "stage_map_hash": p["stage_map_hash"], "x": cam["x"], "y": cam["y"], "psi": cam["psi"],
            "cam_h": cam["cam_h"], "pitch_deg": cam["pitch_deg"], "roll_deg": cam["roll_deg"],
            "beam_soffit": st["beam_soffit"], "slab_soffit": st["slab_soffit"], "slab_above": int(st["slab_above"]),
            "x0": w[0], "y0": w[1], "x1": w[2], "y1": w[3], "seed": SEED, "index": p["index"],
            "pose_tries": p["pose_tries"], "position_draws": p["position_draws"], "target_dist_m": p["target_dist_m"],
            "yaw_offset_deg": p["yaw_offset_deg"], "bim_vis_frac": p["bim_vis_frac"],
            "bim_solo_px": p["bim_solo_px"], "fail_no_target": p["fails"]["no_target"],
            "fail_window": p["fails"]["window"], "fail_view_rule": p["fails"]["view_rule"],
            "fail_vis": p["fails"]["vis"], "grey_share": p["view_metrics"]["grey_share"],
            "box_w_px": p["view_metrics"]["box_w_px"], "edge_margin_px": p["view_metrics"]["edge_margin_px"]}


# ---------------------------------------------------------------------------------------------- rendering
def _render_arms(p: dict) -> dict:
    """{arm: render_crop output} for the accepted pose p (decision 3)."""
    out = {}
    cam, win, key = p["camera"], p["window"], p["target_key"]
    for arm in ARMS:
        if arm == "plain":
            scene, g = p["plain_scene"], _restore(p["state"])
        else:
            g = _restore(p["state"])
            scene = S.build_prisms(p["static"], p["stages"], arm, g, cam, key)
        o = S.render_crop(scene, cam, win, arm, g, key)
        if o["static_vis_frac"] != p["bim_vis_frac"]:
            raise RuntimeError("sample %d arm %s: static vis %r != pose check %r"
                               % (p["index"], arm, o["static_vis_frac"], p["bim_vis_frac"]))
        out[arm] = o
    return out


def render_sample(i: int, split: str, out_root: str, write: bool = True, rule: str = "p0") -> dict:
    """Sample i: pose, three renders, JPEGs written atomically to <out_root>/<arm>/img/<id>.jpg (if write), and the
    shard record {index, pose (poses.csv row), arms {arm: manifest row}, timing}."""
    t0 = time.perf_counter()
    p = sample_pose(i, rule)
    t1 = time.perf_counter()
    outs = _render_arms(p)
    t2 = time.perf_counter()
    rows = {}
    for arm, o in outs.items():
        jpg = S.encode_crop(o)
        path = os.path.join(out_root, arm, "img", p["sample_id"] + ".jpg")
        if write:
            _atomic_bytes(path, jpg)
        rows[arm] = {"sample_id": p["sample_id"], "split": split, "label": p["label"], "vis_frac": float(o["vis_frac"]),
                     "occluded_by": o["occluded_by"], "clutter_tries": int(o["clutter_tries"]), "img": _rel(path),
                     "sha256": hashlib.sha256(jpg).hexdigest(), "static_vis_frac": float(o["static_vis_frac"]),
                     "solo_px": int(o["solo_px"]), "vis_px": int(o["vis_px"]), "jpeg_q": int(o["jpeg_q"])}
    t3 = time.perf_counter()
    return {"index": int(i), "pose": _pose_row(p, split), "arms": rows,
            "t": {"pose": t1 - t0, "render": t2 - t1, "write": t3 - t2}}


def _warm() -> None:
    """Load (or compile, in the parent) every numba kernel with one tiny render per arm."""
    rng = np.random.default_rng([SEED, 999999])
    key = _geom()["keys"][0]
    storey = {"beam_soffit": 2.6, "slab_soffit": 3.05, "slab_above": True}
    static = S.make_static_scene(storey)
    stages = S.sample_stages(key, "formwork", rng)
    cam = S.sample_camera(key, rng)
    win = S.crop_window(key, cam)
    for arm in ARMS:
        g = np.random.default_rng(1)
        sc = S.build_prisms(static, stages, arm, g, cam, key)
        S.render_crop(sc, cam, win, arm, g, key, out_wh=(48, 64))
        S.visibility(sc, cam, win, key, out_wh=(48, 64))


# ---------------------------------------------------------------------------------------------- shards
def _shard_dir(out_root: str) -> str:
    return os.path.join(out_root, "shards")


def read_shards(out_root: str) -> dict:
    """{index: record} from every shard log; torn or unparsable lines are skipped; a duplicate must be identical in
    its image hashes (deterministic re-render)."""
    recs = {}
    d = _shard_dir(out_root)
    if not os.path.isdir(d):
        return recs
    for name in sorted(os.listdir(d)):
        if not name.endswith(".jsonl"):
            continue
        with open(os.path.join(d, name), encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                i = int(r["index"])
                if i in recs:
                    a = {k: v["sha256"] for k, v in recs[i]["arms"].items()}
                    b = {k: v["sha256"] for k, v in r["arms"].items()}
                    if a != b:
                        raise RuntimeError("sample %d logged twice with different images" % i)
                recs[i] = r
    return recs


def _worker(wid: int, out_root: str, splits: list, rule: str, tasks, results) -> None:
    """Worker process: one thread, warm numba cache, then samples from the task queue until the None sentinel.
    After every chunk it sends ('chunk', wid) so that the parent feeds the next one (decision 7). It stops early,
    without an 'exit' message, if its parent process is gone (decision 11)."""
    import multiprocessing as mp
    import queue as _q
    parent = mp.parent_process()

    def parent_alive() -> bool:
        return parent is None or parent.is_alive()

    try:
        import cv2
        cv2.setNumThreads(1)
        _warm()
        path = os.path.join(_shard_dir(out_root), "w%02d.jsonl" % wid)
        orphan = False
        with open(path, "ab") as f:
            if f.tell() > 0:                              # guard against a torn last line of a killed run
                with open(path, "rb") as r:
                    r.seek(-1, os.SEEK_END)
                    if r.read(1) != b"\n":
                        f.write(b"\n")
            results.put(("ready", wid, None))
            while not orphan:
                try:
                    chunk = tasks.get(timeout=2.0)
                except _q.Empty:
                    orphan = not parent_alive()
                    continue
                if chunk is None:
                    break
                for i in chunk:
                    if not parent_alive():
                        orphan = True
                        break
                    rec = render_sample(i, splits[i], out_root, rule=rule)
                    f.write((json.dumps(rec, separators=(",", ":")) + "\n").encode("utf-8"))
                    f.flush()
                    os.fsync(f.fileno())
                    results.put(("done", wid, (i, rec["t"], rec["pose"]["pose_tries"])))
                if not orphan:
                    results.put(("chunk", wid, None))
        if orphan:
            results.cancel_join_thread()                  # nobody reads the results any more: exit without them
            tasks.cancel_join_thread()
            return
        results.put(("exit", wid, None))
    except BaseException as e:                            # report and stop; finished samples stay in the shard
        import traceback
        results.put(("error", wid, "%r\n%s" % (e, traceback.format_exc())))
        if not parent_alive():
            results.cancel_join_thread()
        raise SystemExit(1)                               # exit code 0 means a normal end (decision 7)


class _Log:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg: str) -> None:
        line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def _run_config(n: int, rule: str) -> dict:
    return {"n": int(n), "seed": SEED, "view_rule": rule,
            "split_rule": "per class floor(n_c/10) smallest sha256('%s<i>')" % SPLIT_SALT,
            "provenance": provenance(), "versions": versions()}


def _runs_path(out_root: str) -> str:
    return os.path.join(out_root, "runs.jsonl")


def read_runs(out_root: str) -> list:
    """Timing entries of every run that generated samples (decision 13); torn lines are skipped."""
    out = []
    if os.path.exists(_runs_path(out_root)):
        for line in open(_runs_path(out_root), encoding="utf-8"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _append_run(out_root: str, entry: dict) -> None:
    with open(_runs_path(out_root), "ab") as f:
        f.write((json.dumps(entry, separators=(",", ":")) + "\n").encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())


def _generate(todo: list, workers: int, out_root: str, splits: list, rule: str, log) -> dict:
    """Render the samples in todo with `workers` spawn processes (decisions 7, 11); returns the timing entry.
    Raises SystemExit (after terminating the workers) when a worker fails or dies."""
    import multiprocessing as mp
    import queue as _q
    t_start = time.time()
    tw = time.time()
    _warm()                                          # compile / fill the numba cache once, before the workers
    log("parent numba warm-up %.1f s" % (time.time() - tw))
    ctx = mp.get_context("spawn")
    tasks, results = ctx.Queue(), ctx.Queue()
    tasks.cancel_join_thread()                       # never hang at exit on undelivered chunks (decision 7)
    nw = max(1, min(int(workers), len(todo)))
    chunks = iter([todo[k:k + CHUNK] for k in range(0, len(todo), CHUNK)])
    sentinels = [False]

    def feed(k: int) -> None:
        """Queue up to k more chunks; once they run out, queue one None per worker (once)."""
        for _ in range(k):
            c = next(chunks, None)
            if c is None:
                if not sentinels[0]:
                    for _w in range(nw):
                        tasks.put(None)
                    sentinels[0] = True
                return
            tasks.put(c)

    feed(PREFETCH * nw)
    procs = [ctx.Process(target=_worker, args=(w, out_root, splits, rule, tasks, results), daemon=True)
             for w in range(nw)]
    n_done, ready = 0, 0
    t_first = None
    sums = {"pose": 0.0, "render": 0.0, "write": 0.0, "tries": 0}
    ok = False
    try:
        for pr in procs:
            pr.start()
        _update_lock(out_root, [pr.pid for pr in procs])
        exited = set()
        last = time.time()
        last_check = time.time()
        while len(exited) < nw:
            kind = None
            try:
                kind, wid, payload = results.get(timeout=2.0)
            except _q.Empty:
                pass
            if kind == "ready":
                ready += 1
                if ready == nw:
                    t_first = time.time()
                    log("all %d workers ready after %.1f s" % (nw, t_first - t_start))
            elif kind == "done":
                n_done += 1
                _, t, tries = payload
                for k in ("pose", "render", "write"):
                    sums[k] += t[k]
                sums["tries"] += tries
            elif kind == "chunk":
                feed(1)
            elif kind == "exit":
                exited.add(wid)
            elif kind == "error":
                log("ERROR in worker %d: %s" % (wid, payload))
                raise SystemExit("worker %d failed; finished samples are kept, rerun to resume" % wid)
            if kind is None or time.time() - last_check >= 2.0:
                # liveness check every 2 s even while other workers keep sending messages (a killed worker would
                # otherwise go unnoticed until all others finish). Exit code 0 = normal end (an errored worker
                # exits with 1 after its 'error' message), so an exit-0 worker whose 'exit' message was lost
                # counts as exited.
                last_check = time.time()
                for w, pr in enumerate(procs):
                    if not pr.is_alive():
                        if pr.exitcode == 0:
                            exited.add(w)
                        elif pr.exitcode is not None:
                            t_drain = time.time()               # log a pending 'error' traceback, if any
                            while time.time() - t_drain < 2.0:
                                try:
                                    m = results.get(timeout=0.5)
                                except _q.Empty:
                                    break
                                if m[0] == "error":
                                    log("ERROR in worker %d: %s" % (m[1], m[2]))
                            raise SystemExit("worker %d died (exit codes %s); finished samples are kept, rerun to "
                                             "resume" % (w, [p.exitcode for p in procs]))
            if kind is None:
                continue
            now = time.time()
            if now - last >= 30.0 or (kind == "done" and n_done == len(todo)):
                last = now
                el = now - t_start
                rate = n_done / el if el > 0 else 0.0
                eta = (len(todo) - n_done) / rate if rate > 0 else float("nan")
                log("progress %d/%d (%.1f%%) %.2f samples/s (%.2f renders/s) elapsed %.0f s eta %.0f s; per sample "
                    "pose %.3f s render %.3f s write %.3f s, mean pose tries %.2f" % (
                        n_done, len(todo), 100.0 * n_done / len(todo), rate, 3 * rate, el, eta,
                        sums["pose"] / max(n_done, 1), sums["render"] / max(n_done, 1),
                        sums["write"] / max(n_done, 1), sums["tries"] / max(n_done, 1)))
        for pr in procs:
            pr.join()
        ok = True
    finally:
        if not ok:                                   # error, dead worker or Ctrl+C: stop everything, then exit
            for pr in procs:
                if pr.pid is not None and pr.is_alive():
                    pr.terminate()
            for pr in procs:
                if pr.pid is not None:
                    pr.join(timeout=10)
            results.cancel_join_thread()
    t_end = time.time()
    steady = (n_done / (t_end - t_first)) if t_first and t_end > t_first else None
    log("generated %d samples in %.1f s (%.2f samples/s overall, %s samples/s after warm-up; cpu s per sample: "
        "pose %.3f render %.3f write %.3f)" % (
            n_done, t_end - t_start, n_done / (t_end - t_start), "%.2f" % steady if steady else "n/a",
            sums["pose"] / max(n_done, 1), sums["render"] / max(n_done, 1), sums["write"] / max(n_done, 1)))
    return {"started": time.strftime("%Y-%m-%d %H:%M:%S %z", time.localtime(t_start)), "samples": n_done,
            "wall_s": t_end - t_start, "rate_overall": n_done / (t_end - t_start), "rate_steady": steady,
            "workers": nw, "cpu_s_per_sample": {k: sums[k] / max(n_done, 1) for k in ("pose", "render", "write")},
            "mean_pose_tries": sums["tries"] / max(n_done, 1)}


def run(n: int, workers: int, out_root: str, log_path: str, rule: str = "p0") -> dict:
    """Generate (resumably) samples 0..n-1 with `workers` processes, then merge (decisions 7, 8, 11-13). Holds the
    root's run.lock throughout. Returns merge()'s summary."""
    log = _Log(log_path)
    for arm in ARMS:
        os.makedirs(os.path.join(out_root, arm, "img"), exist_ok=True)
    os.makedirs(_shard_dir(out_root), exist_ok=True)
    _acquire_lock(out_root)
    try:
        cfg = _run_config(n, rule)
        cfg_path = os.path.join(out_root, "run_config.json")
        if os.path.exists(cfg_path):
            old = json.load(open(cfg_path, encoding="utf-8"))
            if old != cfg:
                diff = sorted(k for k in set(old) | set(cfg) if old.get(k) != cfg.get(k))
                raise SystemExit("run_config.json in %s differs from this run in %s; use a fresh --out-root"
                                 % (out_root, diff))
        else:
            _atomic_text(cfg_path, json.dumps(cfg, indent=1))
        splits = split_of(n)
        recs = {i: r for i, r in read_shards(out_root).items() if i < n}
        tv = time.time()
        bad = verify_images(out_root, recs)
        done = set(recs) - bad
        todo = [i for i in range(n) if i not in done]
        log("start n=%d workers=%d view_rule=%s out_root=%s recorded=%d image_check_failed=%d (%.1f s) todo=%d "
            "sim_render=%s" % (n, workers, rule, _rel(out_root), len(recs), len(bad), time.time() - tv, len(todo),
                               cfg["provenance"]["scripts/cmp728/sim_render.py"][:12]))
        if bad:
            log("re-rendering samples with missing or changed images: %s%s" % (
                [sample_id(i) for i in sorted(bad)[:20]], " ..." if len(bad) > 20 else ""))
        if todo:
            _append_run(out_root, _generate(todo, workers, out_root, splits, rule, log))
        summ = merge(out_root, n)
        log("merged: poses.csv %s, %s" % (summ["files"]["poses.csv"][:12], ", ".join(
            "%s manifest %s" % (a, summ["files"]["%s/manifest.csv" % a][:12]) for a in ARMS)))
        return summ
    finally:
        _release_lock(out_root)


# ---------------------------------------------------------------------------------------------- merge
def _csv_text(cols: list, rows: list) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    return buf.getvalue()


def _stats(x) -> dict:
    x = np.asarray(x, float)
    return {"min": float(x.min()), "p05": float(np.percentile(x, 5)), "median": float(np.median(x)),
            "mean": float(x.mean()), "max": float(x.max())}


def merge(out_root: str, n: int) -> dict:
    """Shard records -> poses.csv and <arm>/manifest.csv (sorted by index, atomic) and dataset.json. Every index
    0..n-1 must be present, every record's img path must be <out_root>/<arm>/img/<id>.jpg and every image must
    exist with its recorded sha256. dataset.json 'timing' is read_runs() (decision 13), 'versions' is versions()."""
    recs = read_shards(out_root)
    missing = [i for i in range(n) if i not in recs]
    if missing:
        raise RuntimeError("%d samples missing, first %s" % (len(missing), missing[:10]))
    splits = split_of(n)
    order = [recs[i] for i in range(n)]
    for r in order:
        if r["pose"]["split"] != splits[r["index"]]:
            raise RuntimeError("split mismatch at %d" % r["index"])
        for arm in ARMS:
            want = _rel(os.path.join(out_root, arm, "img", sample_id(r["index"]) + ".jpg"))
            if r["arms"][arm]["img"] != want:
                raise RuntimeError("img path %s != %s (root moved?)" % (r["arms"][arm]["img"], want))
    bad = verify_images(out_root, {r["index"]: r for r in order})
    if bad:
        raise RuntimeError("%d samples with missing or changed images, first %s" % (len(bad), sorted(bad)[:10]))
    files = {}
    t = _csv_text(POSE_COLS, [r["pose"] for r in order])
    _atomic_text(os.path.join(out_root, "poses.csv"), t)
    files["poses.csv"] = hashlib.sha256(t.encode("utf-8")).hexdigest()
    for arm in ARMS:
        t = _csv_text(MANIFEST_COLS, [r["arms"][arm] for r in order])
        _atomic_text(os.path.join(out_root, arm, "manifest.csv"), t)
        files["%s/manifest.csv" % arm] = hashlib.sha256(t.encode("utf-8")).hexdigest()
    summ = summarize(order)
    cfg = json.load(open(os.path.join(out_root, "run_config.json"), encoding="utf-8"))
    summ.update({"n": n, "seed": SEED, "view_rule": cfg.get("view_rule"), "out_root": _rel(out_root),
                 "files": files, "timing": read_runs(out_root), "provenance": provenance(),
                 "versions": versions(), "written": time.strftime("%Y-%m-%d %H:%M:%S %z")})
    _atomic_text(os.path.join(out_root, "dataset.json"), json.dumps(summ, indent=1))
    return summ


def _counts(xs) -> dict:
    out = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return out


def summarize(order: list) -> dict:
    """Class balance, split, pose tries, distances, slab share, and per arm vis_frac / occluded_by / clutter tries."""
    P = [r["pose"] for r in order]
    out = {"class_counts": {s: {c: sum(1 for p in P if p["label"] == c and p["split"] == s) for c in CLASSES}
                            for s in ("train", "val")},
           "slab_above_share_by_class": {c: float(np.mean([p["slab_above"] for p in P if p["label"] == c]))
                                         for c in CLASSES},
           "pose_tries": _stats([p["pose_tries"] for p in P]),
           "pose_tries_hist": {str(k): int(v) for k, v in zip(*np.unique([p["pose_tries"] for p in P],
                                                                        return_counts=True))},
           "target_dist_m": _stats([p["target_dist_m"] for p in P]),
           "bim_vis_frac": _stats([p["bim_vis_frac"] for p in P]),
           "window_w_px": _stats([p["x1"] - p["x0"] for p in P]),
           "grey_share": _stats([p["grey_share"] for p in P]),
           "pose_fail_totals": {k: int(sum(p["fail_" + k] for p in P)) for k in ("no_target", "window", "view_rule",
                                                                                   "vis")},
           "target_counts": dict(sorted(_counts([p["target_key"] for p in P]).items())),
           "distinct_targets": len(set(p["target_key"] for p in P)), "arms": {}}
    for arm in ARMS:
        M = [r["arms"][arm] for r in order]
        tries = np.array([m["clutter_tries"] for m in M])
        vis = np.array([m["vis_frac"] for m in M])
        a = {"vis_frac": _stats(vis), "vis_below_0.5": int((vis < S.VIS_MIN).sum()),
             "occluded_by": {k: int(v) for k, v in zip(*np.unique([m["occluded_by"] for m in M],
                                                                   return_counts=True))},
             "jpeg_q": _stats([m["jpeg_q"] for m in M])}
        if arm == "clutter":
            a["clutter_tries"] = _stats(tries)
            a["clutter_tries_hist"] = {str(k): int(v) for k, v in zip(*np.unique(tries, return_counts=True))}
        out["arms"][arm] = a
    return out


# ---------------------------------------------------------------------------------------------- contact sheets
def contact_ids(n: int, k: int = 36) -> list:
    """k sample indices drawn without replacement with seed CONTACT_SEED (decision 9), sorted."""
    return sorted(int(i) for i in np.random.default_rng(CONTACT_SEED).choice(n, size=min(k, n), replace=False))


def contact_sheet(out_root: str, arm: str, ids: list, dest: str, cols: int = 6) -> str:
    """A cols-wide grid of 144 x 192 thumbnails of <out_root>/<arm>/img/<id>.jpg, each with 'id label v=vis'
    (+ 'c=tries' for clutter) in the top-left corner, read from the arm's manifest. JPEG 90, atomic."""
    import cv2
    man = {r["sample_id"]: r for r in csv.DictReader(open(os.path.join(out_root, arm, "manifest.csv"),
                                                          encoding="utf-8"))}
    tw, th = 144, 192
    rows = int(math.ceil(len(ids) / cols))
    sheet = np.full((rows * th, cols * tw, 3), 255, np.uint8)
    for k, i in enumerate(ids):
        sid = sample_id(i)
        img = cv2.imread(os.path.join(out_root, arm, "img", sid + ".jpg"))
        th_img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        m = man[sid]
        lines = ["%s %s" % (sid, m["label"].replace("starter_bars", "starter")), "v=%.2f" % float(m["vis_frac"])]
        if arm == "clutter":
            lines[1] += " c=%s" % m["clutter_tries"]
        cv2.rectangle(th_img, (0, 0), (118, 24), (0, 0, 0), -1)
        for j, s in enumerate(lines):
            cv2.putText(th_img, s, (2, 10 + 11 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1, cv2.LINE_AA)
        r, c = divmod(k, cols)
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = th_img
        cv2.rectangle(sheet, (c * tw, r * th), ((c + 1) * tw - 1, (r + 1) * th - 1), (255, 255, 255), 1)
    _atomic_bytes(dest, croprule.encode_jpeg(sheet, 90))
    return dest


# ---------------------------------------------------------------------------------------------- smoke checks
def _rerender_check(out_root: str, ids: list, rule: str) -> dict:
    """Re-render samples in this process (no writing) and compare their JPEG sha256 with the manifests."""
    man = {arm: {r["sample_id"]: r for r in csv.DictReader(open(os.path.join(out_root, arm, "manifest.csv"),
                                                                 encoding="utf-8"))} for arm in ARMS}
    n = len(next(iter(man.values())))
    splits = split_of(n)
    res = {}
    for i in ids:
        rec = render_sample(i, splits[i], out_root, write=False, rule=rule)
        res[sample_id(i)] = all(rec["arms"][a]["sha256"] == man[a][sample_id(i)]["sha256"] for a in ARMS)
    return res


def stage_check(out_root: str) -> dict:
    """Recompute every poses.csv row's stage map independently from its stream (default_rng([seed, index]),
    sim_render.sample_storey, then sim_render.sample_stages(target, label, ...)) and compare stage_map_hash
    (decision 1). Also the share of non-target elements in the target's stage (expected 0.6), overall and per
    element (min / max over elements, and for the first key, which the first version forced to the label)."""
    rows = list(csv.DictReader(open(os.path.join(out_root, "poses.csv"), encoding="utf-8")))
    keys = _geom()["keys"]
    same = {k: [0, 0] for k in keys}
    match = 0
    for r in rows:
        rng = np.random.default_rng([int(r["seed"]), int(r["index"])])
        S.sample_storey(rng)
        st = S.sample_stages(r["target_key"], r["label"], rng)
        match += S.stage_map_hash(st) == r["stage_map_hash"]
        for k in keys:
            if k != r["target_key"]:
                same[k][0] += st[k] == r["label"]
                same[k][1] += 1
    share = {k: a / b for k, (a, b) in same.items() if b}
    return {"rows": len(rows), "stage_hash_match": match,
            "neighbour_share": sum(a for a, _ in same.values()) / max(sum(b for _, b in same.values()), 1),
            "per_element_share_min": min(share.values()), "per_element_share_max": max(share.values()),
            "first_key": keys[0], "first_key_share": share.get(keys[0])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=None, help="number of samples (default 30000; 300 with --smoke)")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out-root", default=None, help="default work/out/cmp728/sim (dev/sim_smoke with --smoke)")
    ap.add_argument("--smoke", action="store_true", help="smoke mode (see the module docstring)")
    ap.add_argument("--contact-sheets", action="store_true", help="also write <out-root>/contact_<arm>.jpg")
    ap.add_argument("--view-rule", choices=VIEW_RULES, default=None,
                    help="REQUIRED unless --smoke (decision 10; smoke default p0). p0: poses must also pass the "
                         "real-frame view rule, a deviation from D7 not yet in protocol.md; none: the D7 conditions "
                         "only")
    a = ap.parse_args(argv)
    if a.view_rule is None:
        if not a.smoke:
            ap.error("--view-rule p0|none is required for a non-smoke run: p0 deviates from protocol D7 and needs a "
                     "protocol.md amendment first (module docstring, decision 10)")
        a.view_rule = "p0"
    n = a.n if a.n is not None else (300 if a.smoke else 30000)
    root = a.out_root if a.out_root is not None else (os.path.join(DEV, "sim_smoke") if a.smoke else DEFAULT_ROOT)
    root = os.path.abspath(os.path.join(ROOT, root)) if not os.path.isabs(root) else os.path.abspath(root)
    log_path = DEFAULT_LOG if os.path.normcase(root) == os.path.normcase(DEFAULT_ROOT) else \
        os.path.join(root, "logs", "sim_dataset.log")
    summ = run(n, a.workers, root, log_path, a.view_rule)
    if a.smoke or a.contact_sheets:
        ids = contact_ids(n)
        for arm in ARMS:
            dest = os.path.join(DEV, "sim_smoke_%s.jpg" % arm) if a.smoke else os.path.join(root, "contact_%s.jpg"
                                                                                               % arm)
            contact_sheet(root, arm, ids, dest)
            print("contact sheet", _rel(dest))
    if a.smoke:
        chk = _rerender_check(root, contact_ids(n, 3), a.view_rule)
        summ["rerender_identical"] = chk
        sc = stage_check(root)
        summ["stage_check"] = sc
        print(json.dumps({k: summ[k] for k in ("class_counts", "slab_above_share_by_class", "pose_tries",
                                               "pose_tries_hist", "pose_fail_totals", "target_dist_m",
                                               "bim_vis_frac", "window_w_px", "grey_share", "distinct_targets",
                                               "target_counts", "arms", "timing", "rerender_identical",
                                               "stage_check")},
                         indent=1))
        if not all(chk.values()):
            print("RE-RENDER MISMATCH", chk)
            return 1
        if sc["stage_hash_match"] != sc["rows"]:
            print("STAGE MAP MISMATCH", sc)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
