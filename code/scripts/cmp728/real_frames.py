"""CMP 728: real-frame access and crop re-cutting (protocol D4, D5; CONTRACTS v2 'Real crops').

What it does
- load_views(): the rows of work/out/main_finding/views/views.json (key 'views') for floors '1d' and '2d'. That table
  is the PhD's frozen P0 rule applied to every posed frame (protocol D4: a real frame 'shows' a column iff it is a row
  there). Each returned row is a deep copy of the stored row plus helper fields (see load_views).
- frame_path(): the full 1920x1080 frame of a row, work/frames/Kat_1d/<frame> or work/frames/Kat_2d/<frame>
  (work/frames is a junction to D:).
- recut(): one crop re-cut from the full frame with the shared crop rule (croprule.project_view + croprule.cut +
  croprule.encode_jpeg q90), from the frame's R0 pose plus optional localizer noise (D5).
- window_error() / window_ok(): the D5 gate (zero-noise re-cut window within 2 px of the stored 'window').
- write_crops(): the crop JPEGs work/out/cmp728/real/crops/<variant>/<crop_id>.jpg and the rows of
  work/out/cmp728/real/crops_manifest.csv (contract columns), atomically, plus two sidecars (provenance, flags).

Decisions (the spec is silent on these; each is stated here and in the docstrings below)
- Pose used for cutting (D5 'the frame's R0 pose'): x, y and heading are the row's stored pose.x_m, y_m, heading_deg,
  which are the R0 values at full precision (R0 poses.csv, from croprule.load_r0_poses, holds the same values rounded
  to 1e-4; every row is asserted to agree with the csv within POSE_TOL = 5.1e-5, i.e. the rounding, and the csv is
  the source of pitch and roll, which views.json does not store with R0's sign). The camera height is the stored
  pose.cam_h_m, as in croprule.project_view. Projection is croprule.project_view itself (the pose dict passed to it is
  the csv row with x, y, heading replaced by the full-precision values).
- Window rule: the silhouette edges are rounded to 2 decimals before croprule.window_of, exactly as the PhD's route
  (p0_pool.window_of, following w6_zoom storing edges rounded to 2 decimals). croprule.window_of itself does not round;
  the rounding is done here so croprule needs no change. Measured on all 6,933 rows (geometry only): csv pose and no
  rounding give 6,874 exact windows and 3 rows off by 4 px; full-precision pose plus rounding gives 6,932 exact and
  one row off by 4 px (1d_C97_t0001.50: the 3:4 size k = ceil(nat_w / 3) sits at 236.000, so a 0.005 px edge
  difference flips one size step). Returned left/right edges are unrounded.
- D5 gate: write_crops refuses (ValueError, before anything is cut or written) any selection row, of either
  variant, whose zero-noise window differs from the stored 'window' by more than 2 px (max abs over the 4 numbers).
  window_ok(item) lets a caller (tours.py) exclude such views before choosing. Currently this is 1d_C97_t0001.50
  only; test_real_frames.py checks all rows and fails if that set changes.
- Noise model of recut(): dx, dy are added to the camera position in the plan frame (metres, world x and y, not
  camera-relative); dpsi_deg is added to the heading (degrees, counter-clockwise). Pitch, roll and the camera height
  are not perturbed (D5 names x, y and heading only). Noise values must be finite; -0.0 is stored as 0.0.
- The camera is the frame's own map camera (croprule.load_camera, OPENCV with its small distortion), because that is
  what reproduces the stored windows.
- A row whose silhouette sample falls behind the camera (croprule returns None) raises ValueError: it cannot be cut,
  and silently skipping it would change the tested set.
- Frames are decoded with cv2.imread (BGR), exactly as the PhD's p0_pool.read_frame did, and must be 1920x1080.
- Tours: CONTRACTS fixes the tour seeds at 0, 1, 2; a selection row's tour must be an integral value among them
  (1.0 and '1' are accepted, 1.9, 7 and True are refused).
- Safety (sealed W6 test crops): every cut first checks that (floor code, frame, key) is not one of the PhD's 103
  sealed W6 test crops (p0_common.test_crop_keys(p0_common.load_w6_items())), before the frame is even read, and after
  encoding that the JPEG sha1 is not one of those crops' plain_sha1. p0_common is loaded by file path with importlib
  (not by putting scripts/ on sys.path, which would let any of the ~hundreds of PhD scripts shadow a module name).
  Importing p0_common has only process-level side effects, checked by reading it: os.environ.setdefault(
  'KMP_DUPLICATE_LIB_OK', 'TRUE'), sys.dont_write_bytecode = True and sys.stdout.reconfigure(encoding='utf-8'); it
  reads and writes no file and starts nothing at import time. load_w6_items() reads
  work/out/w6_columns/zoom/items.json (not a sealed path); only the (floor, frame, key) tuples, the t and the
  plain_sha1s of the Kat_2 column items are kept; nothing from it is printed or written.
- D11 flags: the exact-key guard does not cover near-duplicates (other views of a sealed test column a fraction of a
  second away). write_crops therefore writes the non-contract sidecar crops_flags.csv: crop_id, column_id,
  test_column (views.json's flag: the column is one of the 46 sealed K2LAB test columns) and near_sealed (1 if a
  sealed crop of the same column lies within NEAR_SEALED_S = 1.0 s of the view's t, else 0; a boolean only, never the
  sealed key). Downstream (label page) must not show test_column crops before the user's D11 decision.
- Manifest appends are idempotent: a crop_id already in the manifest with identical fields is skipped; the same
  crop_id with any different field (another noise draw, another view, other bytes) is refused (ValueError) and nothing
  is written, because protocol rule 5 forbids silently replacing crops once they may have been predicted on.
- Provenance (CONTRACTS 'Atomic writes and hashes'): the CSV keeps exactly the contract columns. The sidecar
  crops_manifest.provenance.json logs, per write_crops call, the sha256 of this script, croprule.py and site_geom.py,
  of the inputs (views.json, R0 poses, sfm.json cameras, sheet_k13, W6 items.json, p0_common.py), the crop_ids
  written and the crop_ids re-cut and found byte-identical, and the caller's optional `source` dict (e.g. the sha256
  of tours.json and of the calling script). Every manifest row is thus attributed to the code that produced it, even
  when the code changes between calls. The frames used are hashed once (a changed frame is refused).
- Paths in the manifest are repo-relative with forward slashes.
- Caching: views.json, the R0 poses, cameras and elements are read once per process; the cached objects are never
  handed out (load_views and view_by_item return deep copies), so a caller editing a row cannot change later cuts.
"""
from __future__ import annotations

import copy
import csv
import functools
import hashlib
import importlib.util
import io
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import croprule  # noqa: E402
import site_geom  # noqa: E402

ROOT = croprule.ROOT
VIEWS_PATH = os.path.join(ROOT, croprule.VIEWS)
FRAMES_DIR = os.path.join(ROOT, "work", "frames")
P0_COMMON = os.path.join(ROOT, "scripts", "p0_common.py")
OUT_REAL = os.path.join(ROOT, "work", "out", "cmp728", "real")
FLOOR_CODES = ("1d", "2d")
FLOOR_NAME = {v["code"]: k for k, v in site_geom.FLOORS.items()}           # {'1d': 'Kat_1', '2d': 'Kat_2'}
VARIANTS = ("noise", "zero")
TOURS = (0, 1, 2)                                                           # CONTRACTS: tour seeds 0, 1, 2
JPEG_Q = 90
WINDOW_TOL_PX = 2                                                           # D5: zero-noise window within 2 px
POSE_TOL = 5.1e-5                                                           # stored vs R0 csv (rounded to 1e-4)
EDGE_DECIMALS = 2                                                           # p0_pool.window_of rounds edges
NEAR_SEALED_S = 1.0
MANIFEST_COLUMNS = ["crop_id", "variant", "floor", "tour", "column_id", "view_item", "frame", "frame_path",
                    "noise_dx", "noise_dy", "noise_dpsi_deg", "x0", "y0", "x1", "y1", "crop_path", "sha256"]
FLAG_COLUMNS = ["crop_id", "column_id", "test_column", "near_sealed"]


# ----------------------------------------------------------------------------------------------- helpers

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha1_bytes(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(path: str) -> str:
    """Repo-relative path with forward slashes."""
    return os.path.relpath(os.path.abspath(path), ROOT).replace(os.sep, "/")


def _atomic_write_bytes(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(path + ".tmp", path)


def _csv_bytes(rows, columns) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


# ----------------------------------------------------------------------------------------------- views

@functools.lru_cache(maxsize=1)
def _views_rows() -> tuple:
    """The stored rows of floors 1d and 2d, read once (views.json is ~10 MB). Private: never handed out."""
    with open(VIEWS_PATH, encoding="utf-8") as f:
        v = json.load(f)["views"]
    return tuple(r for r in v if r["floor"] in FLOOR_CODES)


@functools.lru_cache(maxsize=1)
def _views_by_item() -> dict:
    """{item: cached stored row}. Private: write_crops reads it, callers get deep copies via view_by_item."""
    return {r["item"]: r for r in _views_rows()}


@functools.lru_cache(maxsize=None)
def _floor_ctx(floor_code: str):
    """(R0 poses {frame: row}, map camera, elements) of a floor, loaded once. Private."""
    return croprule.load_r0_poses(floor_code), croprule.load_camera(floor_code), croprule.load_elements()


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def cut_pose(row: dict) -> dict:
    """The pose a row is cut from, as a croprule.project_view pose dict (a new dict): the frame's R0 poses.csv row with
    x_m, y_m, heading_deg replaced by the row's stored full-precision values (ValueError if they differ from the csv by
    more than POSE_TOL, i.e. more than its 1e-4 rounding); pitch_deg and roll_deg are R0's."""
    p = _floor_ctx(row["floor"])[0][row["frame"]]
    st = row["pose"]
    for a in ("x_m", "y_m", "heading_deg"):
        d = float(p[a]) - float(st[a])
        if a == "heading_deg":
            d = _wrap_deg(d)
        if abs(d) > POSE_TOL:
            raise ValueError("stored pose %s of %s differs from R0 poses.csv by %.3g" % (a, row.get("item"), d))
    return dict(p, x_m=float(st["x_m"]), y_m=float(st["y_m"]), heading_deg=float(st["heading_deg"]))


def load_views() -> list[dict]:
    """The views.json rows of floors '1d' and '2d' (deep copies; the cache is never handed out).

    Every stored field is kept unchanged ('floor' stays the PhD floor code, 'pose' stays the stored pose). Added
    helper fields:
      floor_code  '1d' | '2d' (= the stored 'floor')
      floor_name  'Kat_1' | 'Kat_2'
      column_id   '<floor code>_<key>', e.g. '2d_S9021@23'
      pose_r0     the pose used for cutting (cut_pose): {x, y, psi (rad, CCW from +x), heading_deg, pitch_deg,
                  roll_deg, cam_h (= stored pose.cam_h_m)}. x, y, heading are the stored full-precision R0 values;
                  pitch and roll are R0's (the stored 'pose' roll has the opposite sign convention).
    """
    out = []
    for r in _views_rows():
        p = cut_pose(r)
        d = copy.deepcopy(r)
        d["floor_code"] = r["floor"]
        d["floor_name"] = FLOOR_NAME[r["floor"]]
        d["column_id"] = "%s_%s" % (r["floor"], r["key"])
        d["pose_r0"] = {"x": p["x_m"], "y": p["y_m"], "psi": math.radians(p["heading_deg"]),
                        "heading_deg": p["heading_deg"], "pitch_deg": float(p["pitch_deg"]),
                        "roll_deg": float(p["roll_deg"]), "cam_h": float(r["pose"]["cam_h_m"])}
        out.append(d)
    return out


def view_by_item(item: str) -> dict:
    """A deep copy of the stored views.json row of an item name (KeyError if absent)."""
    return copy.deepcopy(_views_by_item()[item])


def frame_path(floor_code: str, frame: str) -> str:
    """Absolute path of a real frame: work/frames/Kat_<floor code>/<frame>. FileNotFoundError if it does not exist."""
    if floor_code not in FLOOR_CODES:
        raise ValueError("floor code must be one of %s, got %r" % (FLOOR_CODES, floor_code))
    p = os.path.join(FRAMES_DIR, "Kat_%s" % floor_code, frame)
    if not os.path.isfile(p):
        raise FileNotFoundError("frame not found: %s" % p)
    return p


def read_frame(floor_code: str, frame: str) -> np.ndarray:
    """The frame as decoded by cv2.imread (BGR uint8, 1080x1920x3), as the PhD's p0_pool.read_frame. Never shown."""
    import cv2
    p = frame_path(floor_code, frame)
    img = cv2.imread(p)
    if img is None:
        raise IOError("frame unreadable: %s" % p)
    if img.shape[:2] != (croprule.FRAME_H, croprule.FRAME_W):
        raise ValueError("frame is not %dx%d: %s %s" % (croprule.FRAME_W, croprule.FRAME_H, p, img.shape))
    return img


# ----------------------------------------------------------------------------------------------- sealed test crops

@functools.lru_cache(maxsize=1)
def _p0_common():
    """scripts/p0_common.py loaded by file path (standard library only; import side effects in the module docstring)."""
    spec = importlib.util.spec_from_file_location("p0_common", P0_COMMON)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@functools.lru_cache(maxsize=1)
def _sealed_items() -> tuple:
    """The 103 sealed W6 Kat_2 column items, reduced to (floor, frame, key, t, plain_sha1). Private, never printed."""
    C = _p0_common()
    items = C.load_w6_items()
    keys = C.test_crop_keys(items)                     # SystemExit unless 103 crops of 46 columns
    out = tuple((i["floor"], i["frame"], i["key"], float(i["t"]), i["crop"]["plain_sha1"])
                for i in items if i["floor"] == "2d" and i["kind"] == "column")
    if {o[:3] for o in out} != set(keys):
        raise SystemExit("sealed items and p0_common.test_crop_keys disagree")
    return out


@functools.lru_cache(maxsize=1)
def sealed_test_crops() -> tuple[frozenset, frozenset]:
    """(keys, sha1s) of the PhD's 103 sealed W6 test crops: keys = {(floor code, frame, key)} from
    p0_common.test_crop_keys(p0_common.load_w6_items()) (which itself exits unless 103 crops of 46 columns), sha1s =
    their crop plain_sha1 (the JPEG bytes they were stored as). Nothing from it is printed."""
    C = _p0_common()
    items = _sealed_items()
    keys = frozenset(i[:3] for i in items)
    sha1s = frozenset(i[4] for i in items)
    if len(keys) != C.N_TEST_CROPS or len(sha1s) != C.N_TEST_CROPS:
        raise SystemExit("sealed test set has %d keys and %d sha1s, expected %d" % (len(keys), len(sha1s),
                                                                                   C.N_TEST_CROPS))
    return keys, sha1s


@functools.lru_cache(maxsize=1)
def _sealed_times() -> dict:
    """{(floor, key): sorted tuple of t} of the sealed crops (for the near_sealed flag only)."""
    out = {}
    for f, _, k, t, _ in _sealed_items():
        out.setdefault((f, k), []).append(t)
    return {k: tuple(sorted(v)) for k, v in out.items()}


def near_sealed(row: dict) -> bool:
    """True if a sealed W6 test crop of the same floor and key lies within NEAR_SEALED_S of the row's t."""
    return any(abs(t - float(row["t"])) <= NEAR_SEALED_S for t in _sealed_times().get((row["floor"], row["key"]), ()))


def assert_not_sealed(floor_code: str, frame: str, key: str) -> None:
    """SystemExit if (floor code, frame, key) is one of the 103 sealed W6 test crops (the value is not printed)."""
    if (floor_code, frame, key) in sealed_test_crops()[0]:
        raise SystemExit("refused: this view is one of the PhD's sealed W6 test crops")


def sealed_overlap_count(rows) -> int:
    """How many rows have a (floor, frame, key) among the sealed W6 test crops (views.json should give 0)."""
    keys = sealed_test_crops()[0]
    return sum((r["floor"], r["frame"], r["key"]) in keys for r in rows)


# ----------------------------------------------------------------------------------------------- recut

def window_of_edges(L, R, W_: int = croprule.FRAME_W, H_: int = croprule.FRAME_H) -> list[int]:
    """The P0 window of silhouette edges as the PhD's route computes it: edges rounded to 2 decimals
    (p0_pool.window_of), then croprule.window_of."""
    L = np.round(np.asarray(L, float), EDGE_DECIMALS)
    R = np.round(np.asarray(R, float), EDGE_DECIMALS)
    return [int(v) for v in croprule.window_of(L, R, W_, H_)]


def project(row: dict, dx: float = 0.0, dy: float = 0.0, dpsi_deg: float = 0.0):
    """(left (12x2), right (12x2), window [x0, y0, x1, y1)) of a views.json row from its cut pose (cut_pose) plus
    noise: croprule.project_view with that pose, the floor's map camera and elements; window by window_of_edges.
    Geometry only, no image is read. ValueError if a silhouette sample is behind the camera."""
    _, cam, elements = _floor_ctx(row["floor"])
    res = croprule.project_view(row, {row["frame"]: cut_pose(row)}, cam, elements, dxy=(float(dx), float(dy)),
                                dpsi_deg=float(dpsi_deg))
    if res is None:
        raise ValueError("silhouette behind the camera: %s (dx %s, dy %s, dpsi %s)" % (row["item"], dx, dy, dpsi_deg))
    L, R, _ = res
    return L, R, window_of_edges(L, R, cam.width, cam.height)


def window_error(row: dict) -> int:
    """Max abs difference (px, over x0, y0, x1, y1) between the zero-noise re-cut window and the stored 'window'."""
    return int(max(abs(a - b) for a, b in zip(project(row)[2], row["window"])))


def window_ok(item: str) -> bool:
    """D5 gate of a views.json item: zero-noise window within WINDOW_TOL_PX of the stored one. Views failing it must
    not be used (write_crops refuses them)."""
    return window_error(_views_by_item()[item]) <= WINDOW_TOL_PX


def recut(row: dict, dx: float = 0.0, dy: float = 0.0, dpsi_deg: float = 0.0, img: np.ndarray | None = None,
          use_stored_edges: bool = False) -> dict:
    """Re-cut one views.json row from its full frame (protocol D5).

    dx, dy: metres added to the camera x, y (plan frame); dpsi_deg: degrees added to the heading. The sealed check runs
    before the frame is read. `img` may pass the already decoded frame (from read_frame) to avoid decoding one frame
    several times; it must be that row's frame. recut does not apply the D5 2 px gate (write_crops does).
    use_stored_edges (default False; zero noise only): take the row's stored left/right edges instead of projecting
    the pose, which reproduces the PhD's crop byte for byte. Off by default because D5 cuts from the R0 pose. Zero-noise
    differences of the default have two causes, both handled in project(): the 1e-4 rounding of R0 poses.csv (hence
    the stored full-precision x, y, heading) and the PhD's rounding of edges to 2 decimals before the window rule
    (hence window_of_edges). What remains is 1 of 6,933 rows whose 3:4 size sits exactly at a ceil boundary
    (1d_C97_t0001.50, 4 px; see the module docstring).
    Returns {crop_bgr (768x576x3 uint8, before JPEG), window [x0, y0, x1, y1) in frame pixels, left, right (12x2
    float), jpeg_bytes (q90), sha256 and sha1 of jpeg_bytes, scale, grey_share}.
    """
    assert_not_sealed(row["floor"], row["frame"], row["key"])
    if use_stored_edges:
        if dx or dy or dpsi_deg:
            raise ValueError("use_stored_edges is for zero noise only")
        L, R = np.asarray(row["left"], float), np.asarray(row["right"], float)
        win = window_of_edges(L, R)
    else:
        L, R, win = project(row, dx, dy, dpsi_deg)
    if img is None:
        img = read_frame(row["floor"], row["frame"])
    crop, scale, grey = croprule.cut(img, win)
    jpg = croprule.encode_jpeg(crop, q=JPEG_Q)
    s1 = sha1_bytes(jpg)
    if s1 in sealed_test_crops()[1]:
        raise SystemExit("refused: a cut is byte-identical to one of the PhD's sealed W6 test crops")
    return {"crop_bgr": crop, "window": [int(v) for v in win], "left": L, "right": R, "jpeg_bytes": jpg,
            "sha256": sha256_bytes(jpg), "sha1": s1, "scale": float(scale), "grey_share": float(grey)}


# ----------------------------------------------------------------------------------------------- write crops

def _tour_of(s: dict) -> int:
    """The tour seed of a selection row: an integral value in TOURS (int, integral float or digit string); booleans,
    non-integral values and other seeds raise ValueError (int() would silently truncate 1.9 to 1)."""
    t = s.get("tour")
    if isinstance(t, bool) or t is None:
        raise ValueError("selection row tour must be one of %s, got %r" % (TOURS, t))
    try:
        f = float(t)
    except (TypeError, ValueError):
        raise ValueError("selection row tour must be one of %s, got %r" % (TOURS, t)) from None
    if not f.is_integer() or int(f) not in TOURS:
        raise ValueError("selection row tour must be one of %s, got %r" % (TOURS, t))
    return int(f)


def crop_id(variant: str, floor_code: str, key: str, tour) -> str:
    """CONTRACTS: '<variant>_<floor code>_<key>_tour<k>' (tour validated by _tour_of)."""
    return "%s_%s_%s_tour%d" % (variant, floor_code, key, _tour_of({"tour": tour}))


def _noise_of(s: dict):
    """(dx, dy, dpsi_deg) of a selection row: 'noise_dx', 'noise_dy', 'noise_dpsi_deg' (the manifest names) or 'dx',
    'dy', 'dpsi_deg'; a missing value is 0. Both spellings given with different values is an error, as is a
    non-finite value. float(x) + 0.0 turns -0.0 into 0.0, so the stored text does not depend on the zero's sign."""
    out = []
    for a, b in (("noise_dx", "dx"), ("noise_dy", "dy"), ("noise_dpsi_deg", "dpsi_deg")):
        va, vb = s.get(a), s.get(b)
        if va is not None and vb is not None and float(va) != float(vb):
            raise ValueError("selection row gives %s=%s and %s=%s" % (a, va, b, vb))
        x = float(va if va is not None else (vb if vb is not None else 0.0)) + 0.0
        if not math.isfinite(x):
            raise ValueError("selection row %s is not finite: %r" % (a, x))
        out.append(x)
    return tuple(out)


def _fmt(v) -> str:
    return repr(float(v)) if isinstance(v, float) else str(v)


def _read_csv(path: str, columns) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames != columns:
            raise ValueError("%s has columns %s, expected %s" % (path, rd.fieldnames, columns))
        return list(rd)


def _code_sha256() -> dict:
    return {rel(p): sha256_file(p) for p in (os.path.abspath(__file__), os.path.abspath(croprule.__file__),
                                             os.path.abspath(site_geom.__file__))}


def _inputs_sha256() -> dict:
    inputs = [VIEWS_PATH, P0_COMMON, _p0_common().W6_ITEMS, os.path.join(ROOT, croprule.SHEET)]
    inputs += [os.path.join(ROOT, croprule.POSES[f]) for f in FLOOR_CODES]
    inputs += [os.path.join(ROOT, croprule.SFM[f]) for f in FLOOR_CODES]
    return {rel(p): sha256_file(p) for p in inputs}


def write_crops(selection, variant: str, out_root: str | None = None, source: dict | None = None) -> list[dict]:
    """Cut and write the crops of a selection; returns the manifest rows written now (as strings).

    selection: iterable of dicts {variant, floor_code, tour, key, view_item, noise_dx, noise_dy, noise_dpsi_deg}
      (dx/dy/dpsi_deg accepted as aliases of the noise fields). Every row's variant must equal `variant`; view_item
      must be a views.json item of that floor and key; tour must be 0, 1 or 2. Variant 'zero' requires zero noise.
      Every row must pass the D5 gate (window_ok), whatever its variant.
    out_root: default work/out/cmp728/real; tests pass a folder under work/out/cmp728/dev/.
    source: optional JSON-able dict logged with this write in the provenance (e.g. {'tours.json': sha256,
      'script': sha256 of the caller}).
    Writes <out_root>/crops/<variant>/<crop_id>.jpg (each atomically), then <out_root>/crops_manifest.csv (the old
    rows plus the new, rewritten atomically), <out_root>/crops_flags.csv (D11 flags of every manifest row) and
    <out_root>/crops_manifest.provenance.json. Everything is validated, cut and checked in memory first; a failed
    check (D5 gate, sealed key or bytes, conflict with an existing crop_id) raises before anything is written.
    Frames are decoded once per frame.
    """
    if variant not in VARIANTS:
        raise ValueError("variant must be one of %s" % (VARIANTS,))
    if source is not None:
        json.dumps(source)                                                  # must be JSON-able
    out_root = out_root or OUT_REAL
    man_path = os.path.join(out_root, "crops_manifest.csv")
    flags_path = os.path.join(out_root, "crops_flags.csv")
    prov_path = os.path.join(out_root, "crops_manifest.provenance.json")
    old = _read_csv(man_path, MANIFEST_COLUMNS)
    old_by_id = {r["crop_id"]: r for r in old}
    index = _views_by_item()

    sel = []
    for s in selection:
        if s.get("variant", variant) != variant:
            raise ValueError("selection row of variant %r in a %r call" % (s.get("variant"), variant))
        v = index[s["view_item"]]
        if v["floor"] != s["floor_code"] or v["key"] != s["key"]:
            raise ValueError("view_item %s is %s/%s, selection says %s/%s"
                             % (s["view_item"], v["floor"], v["key"], s["floor_code"], s["key"]))
        tour = _tour_of(s)
        n = _noise_of(s)
        if variant == "zero" and any(x != 0.0 for x in n):
            raise ValueError("variant 'zero' with nonzero noise: %s" % (n,))
        assert_not_sealed(v["floor"], v["frame"], v["key"])
        werr = window_error(v)
        if werr > WINDOW_TOL_PX:
            raise ValueError("D5 gate: the zero-noise window of %s is %d px from views.json (> %d px); this view "
                             "cannot be used" % (v["item"], werr, WINDOW_TOL_PX))
        sel.append((s, v, n, tour))
    ids = [crop_id(variant, s["floor_code"], s["key"], tour) for s, _, _, tour in sel]
    if len(set(ids)) != len(ids):
        raise ValueError("crop_ids repeat within the selection")

    new_rows, frames_used = [], {}
    sel_order = sorted(range(len(sel)), key=lambda i: (sel[i][1]["floor"], sel[i][1]["frame"]))
    cur_frame, img = None, None
    for i in sel_order:
        s, v, (dx, dy, dpsi), tour = sel[i]
        if (v["floor"], v["frame"]) != cur_frame:
            cur_frame = (v["floor"], v["frame"])
            img = read_frame(*cur_frame)
            fp = frame_path(*cur_frame)
            frames_used[rel(fp)] = sha256_file(fp)
        c = recut(v, dx, dy, dpsi, img=img)
        cid = ids[i]
        crop_path = os.path.join(out_root, "crops", variant, cid + ".jpg")
        x0, y0, x1, y1 = c["window"]
        row = {"crop_id": cid, "variant": variant, "floor": FLOOR_NAME[v["floor"]], "tour": tour,
               "column_id": "%s_%s" % (v["floor"], v["key"]), "view_item": v["item"], "frame": v["frame"],
               "frame_path": rel(frame_path(v["floor"], v["frame"])), "noise_dx": dx, "noise_dy": dy,
               "noise_dpsi_deg": dpsi, "x0": x0, "y0": y0, "x1": x1, "y1": y1, "crop_path": rel(crop_path),
               "sha256": c["sha256"]}
        row = {k: _fmt(row[k]) for k in MANIFEST_COLUMNS}
        new_rows.append((i, row, crop_path, c["jpeg_bytes"]))
    new_rows.sort(key=lambda t: t[0])                                       # manifest order = selection order

    to_write, reverified = [], []
    for _, row, crop_path, jpg in new_rows:
        prev = old_by_id.get(row["crop_id"])
        if prev is not None:
            if prev != row:
                diff = [k for k in MANIFEST_COLUMNS if prev[k] != row[k]]
                raise ValueError("crop_id %s exists with other %s; refusing to replace" % (row["crop_id"], diff))
            if not os.path.isfile(crop_path) or sha256_file(crop_path) != row["sha256"]:
                raise ValueError("crop file of %s is missing or differs from the manifest" % row["crop_id"])
            reverified.append(row["crop_id"])
            continue
        if os.path.exists(crop_path) and sha256_file(crop_path) != row["sha256"]:
            raise ValueError("crop file %s exists with other bytes and no manifest row" % crop_path)
        to_write.append((row, crop_path, jpg))

    prov = {}
    if os.path.exists(prov_path):
        with open(prov_path, encoding="utf-8") as f:
            prov = json.load(f)
    frames_all = dict(prov.get("frames_sha256", {}))
    for k, h in frames_used.items():
        if k in frames_all and frames_all[k] != h:
            raise ValueError("frame %s changed since an earlier write (sha256)" % k)
        frames_all[k] = h

    for row, crop_path, jpg in to_write:
        _atomic_write_bytes(crop_path, jpg)
        if sha256_file(crop_path) != row["sha256"]:
            raise IOError("written crop does not hash to its sha256: %s" % crop_path)
    rows = old + [r for r, _, _ in to_write]
    man_bytes = _csv_bytes(rows, MANIFEST_COLUMNS)
    _atomic_write_bytes(man_path, man_bytes)

    flags = []
    for r in rows:                                                          # recomputed for every row: idempotent
        v = index[r["view_item"]]
        flags.append({"crop_id": r["crop_id"], "column_id": r["column_id"], "test_column": int(bool(v["test_column"])),
                      "near_sealed": int(near_sealed(v))})
    flags_bytes = _csv_bytes(flags, FLAG_COLUMNS)
    _atomic_write_bytes(flags_path, flags_bytes)

    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    code, inputs = _code_sha256(), _inputs_sha256()
    prov = {"updated": now, "note": "script_sha256 / inputs_sha256 at the top level are those of the latest write; "
                                    "each entry of 'writes' records the hashes of the code and inputs that wrote "
                                    "(crop_ids_new) or re-verified byte for byte (crop_ids_reverified) its rows",
            "script_sha256": code, "inputs_sha256": inputs,
            "manifest": rel(man_path), "manifest_sha256": sha256_bytes(man_bytes), "n_rows": len(rows),
            "flags": rel(flags_path), "flags_sha256": sha256_bytes(flags_bytes),
            "jpeg_q": JPEG_Q, "frames_sha256": dict(sorted(frames_all.items())),
            "writes": prov.get("writes", []) + [{"time": now, "variant": variant, "n_new": len(to_write),
                                                  "n_skipped_identical": len(reverified),
                                                  "crop_ids_new": [r["crop_id"] for r, _, _ in to_write],
                                                  "crop_ids_reverified": reverified,
                                                  "script_sha256": code, "inputs_sha256": inputs,
                                                  "source": source}]}
    _atomic_write_bytes(prov_path, json.dumps(prov, indent=1, ensure_ascii=False).encode("utf-8"))
    return [r for r, _, _ in to_write]
