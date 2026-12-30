"""The shared frame plan of the three simulators: format samedata-plan/1 (plan Task 1, spec section 5.1).

A plan lists scene draws and frames that the 2.5-D copy (scripts/samedata/sim25d), the browser copy
(scripts/samedata/sim3d) and the comparison all read, so that the three simulators render the same place, angle and
scene content. It is written once, as work/out/samedata/plans/<name>.json in LF bytes with <name>.json.sha256 beside
it, and it is compared by the sha256 of its bytes, so a plan is never rewritten.

The plan is a JSON object with exactly these keys, in this order:
- format "samedata-plan/1", name (a plain name: letters, digits, '_' and '-'), scene_id (paths.SCENE_ID), dataset (the
  base dataset's folder name) and config_sha256: the sha256 of paths.json_bytes of the dataset's config.json content
  as frame_ref.confirm_base_dataset returns it (the dataset is read through frame_ref only, so its file bytes are
  never read here);
- draws, sorted by key, each {"key": the draw key cNNN_dNN, "scene_draw": the draw's scene_draw exactly as the
  dataset's meta.json holds it (frame_ref.DRAW_FIELDS), "storeys": the frame records' storey records
  (frame_ref.STOREY_FIELDS), which the 2.5-D copy checks the draw's effective states against}; every draw is used;
- frames, each {"key", "draw" (an index into draws), "source" ("dataset" or "tour"), "kind" (target, walk or drone
  for a dataset frame; the tour's vehicle, robot or drone, for a tour sample), "camera_storey" (the storey whose
  floor_top lies within HEIGHT_TOL_M of z - h; None where h is None, as for drone poses), "pose" (POSE_KEYS, the
  meta.json form, h None for drone poses) and "exposure"}. Dataset frames come first, in key order, then the tour
  samples in the order given.

Dataset frames are frame_ref.select_draws records of the base dataset and keep their pose, draw and exposure exactly.
A tour sample "<stem>-<index:04d>" is traj_read.camera_samples(traj_read.read(stem))[index] of a tour whose meta
names the plan's dataset, of the draw that its meta names (whose scene_draw must equal the dataset's), with the
browser's central exposure TOUR_EXPOSURE.

Interface:
    build_plan(name, dataset, keys, tours) -> dict; write_plan(plan) -> str; read_plan(name_or_path) -> dict (a plain
    name or a file directly in PLANS_DIR; check_in_plans_dir refuses any other path with PermissionError before
    anything is opened); check_plan(plan) -> None; camera_storey(pose, floor_tops) -> int | None; plan_bytes(plan) ->
    bytes; write_new(path, data) -> None (the exclusive writer that the samedata tools share).
PLANS_DIR and OUT_ROOT are read at call time (the tests point them at pytest's tmp_path). The module appends
scripts/isaac to sys.path and imports Isaac's engine-free ports from there (paths, frame_ref, traj_read, scene_pkg);
it copies none of them.
"""
from __future__ import annotations

import hashlib
import json
import math
import numbers
import os
import re
import sys

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ISAAC_DIR = os.path.join(PROJECT, "scripts", "isaac")
if ISAAC_DIR not in sys.path:
    sys.path.append(ISAAC_DIR)

import frame_ref  # noqa: E402  (Isaac's dataset reader: the only way into a base dataset)
import paths  # noqa: E402
import scene_pkg  # noqa: E402
import traj_read  # noqa: E402

FORMAT = "samedata-plan/1"
OUT_ROOT = os.path.join(PROJECT, "work", "out", "samedata")
PLANS_DIR = os.path.join(OUT_ROOT, "plans")
TOUR_EXPOSURE = 0.9                            # the browser's central exposure, for tour samples (spec 5.1)
HEIGHT_TOL_M = 0.001                           # the 1 mm height check: z - h against the camera storey's floor_top
POSE_KEYS = ("x", "y", "z", "h", "yaw_deg", "pitch_deg", "roll_deg")
SOURCES = ("dataset", "tour")
DATASET_KINDS = frame_ref.MODES                # target, walk, drone
TOUR_KINDS = ("robot", "drone")
TOP_KEYS = ("format", "name", "scene_id", "dataset", "config_sha256", "draws", "frames")
DRAW_KEYS = ("key", "scene_draw", "storeys")
FRAME_KEYS = ("key", "draw", "source", "kind", "camera_storey", "pose", "exposure")
DRAW_KEY = re.compile(r"c([0-9]{3,})_d([0-9]{2,})")
FRAME_KEY = re.compile(r"c([0-9]{3,})_f([0-9]{4,})")
TOUR_KEY = re.compile(r"([A-Za-z0-9_-]+)-([0-9]{4,})")
SHA256 = re.compile(r"[0-9a-f]{64}")


# ------------------------------------------------------------------------------------------------ building

def build_plan(name: str, dataset: str, keys: list[str], tours: list[tuple[str, list[int]]]) -> dict:
    """The plan name of the frames keys of the base dataset dataset and the camera samples of tours, [(tour stem,
    [sample index, ...]), ...] (module docstring). The tours are read first, so that a tour whose meta names another
    dataset is refused (ValueError) before the dataset is walked. ValueError also for a name, dataset or stem that is
    not plain, a key that is not a frame key or comes twice, a sample index outside the tour, a key the dataset lacks
    (frame_ref.select_draws refuses a draw without frames), a draw whose frame records differ in scene_draw or storeys,
    a tour whose scene_draw is not the dataset's, and a pose whose z - h is not within 1 mm of one floor top."""
    for value, what in ((name, "plan name"), (dataset, "dataset")):
        if not paths.is_plain(value):
            raise ValueError(f"{value!r} is not a plain {what}")
    keys = list(keys)
    for key in keys:
        if not isinstance(key, str) or FRAME_KEY.fullmatch(key) is None:
            raise ValueError(f"{key!r} is not a dataset frame key (cNNN_fNNNN)")
    if len(set(keys)) != len(keys):
        raise ValueError(f"a frame key comes twice in {keys}")
    tour_rows = _tour_rows(dataset, tours)
    wanted = {_draw_of_key(key) for key in keys} | {row["draw"] for row in tour_rows}
    folder = os.path.join(paths.DATASETS_DIR, dataset)
    records = frame_ref.select_draws(folder, sorted(wanted)) if wanted else []
    config = frame_ref.confirm_base_dataset(folder)
    by_key = {r["key"]: r for r in records}
    draws = _draws(records, wanted)
    index = {d["key"]: i for i, d in enumerate(draws)}
    tops = floor_tops()
    frames = []
    for key in sorted(keys):
        if key not in by_key:
            raise ValueError(f"{dataset}: no frame {key}")
        rec = by_key[key]
        pose = {k: rec["pose"][k] for k in POSE_KEYS}
        frames.append({"key": key, "draw": index[rec["draw"]], "source": "dataset", "kind": rec["mode"],
                       "camera_storey": camera_storey(pose, tops), "pose": pose, "exposure": rec["exposure"]})
    for row in tour_rows:
        if row["scene_draw"] != draws[index[row["draw"]]]["scene_draw"]:
            raise ValueError(f"tour {row['stem']}: its scene_draw is not that of {dataset}'s draw {row['draw']}")
        storey = camera_storey(row["pose"], tops)
        if row["kind"] == "robot" and storey != row["storey"]:
            raise ValueError(f"{row['key']}: camera storey {storey}, but the tour runs on storey {row['storey']}")
        frames.append({"key": row["key"], "draw": index[row["draw"]], "source": "tour", "kind": row["kind"],
                       "camera_storey": storey, "pose": row["pose"], "exposure": TOUR_EXPOSURE})
    plan = {"format": FORMAT, "name": name, "scene_id": paths.SCENE_ID, "dataset": dataset,
            "config_sha256": hashlib.sha256(paths.json_bytes(config)).hexdigest(), "draws": draws, "frames": frames}
    check_plan(plan)
    return plan


def _draw_of_key(key: str) -> str:
    """The draw key of a dataset frame key: c<combo>_d<frame // DRAW_EVERY>, as frame_ref.draw_key names it."""
    combo, frame = (int(g) for g in FRAME_KEY.fullmatch(key).groups())
    return f"c{combo:03d}_d{frame // frame_ref.DRAW_EVERY:02d}"


def _tour_rows(dataset: str, tours) -> list[dict]:
    """The rows of the tour samples: {stem, key, kind, draw, scene_draw, storey, pose}, in the order given."""
    rows, seen = [], set()
    for stem, indices in tours:
        if not paths.is_plain(stem):
            raise ValueError(f"{stem!r} is not a plain tour stem")
        content = traj_read.read(stem)
        meta = content["meta"]
        if meta.get("dataset") != dataset:
            raise ValueError(f"tour {stem} names the dataset {meta.get('dataset')!r}, not {dataset!r}")
        if meta.get("vehicle") not in TOUR_KINDS:
            raise ValueError(f"tour {stem}: vehicle {meta.get('vehicle')!r} is not one of {TOUR_KINDS}")
        if not isinstance(meta.get("draw"), str) or DRAW_KEY.fullmatch(meta["draw"]) is None:
            raise ValueError(f"tour {stem}: draw {meta.get('draw')!r} is not a draw key")
        samples = traj_read.camera_samples(content)
        for i in indices:
            if isinstance(i, bool) or not isinstance(i, numbers.Integral) or not 0 <= i < len(samples):
                raise ValueError(f"tour {stem}: no camera sample {i!r} (it has {len(samples)})")
            key = f"{stem}-{int(i):04d}"
            if key in seen:
                raise ValueError(f"tour sample {key} comes twice")
            seen.add(key)
            pose = {k: samples[i]["pose"][k] for k in POSE_KEYS}
            rows.append({"stem": stem, "key": key, "kind": meta["vehicle"], "draw": meta["draw"],
                         "scene_draw": meta["scene_draw"], "storey": meta.get("storey"), "pose": pose})
    return rows


def _draws(records: list[dict], wanted: set) -> list[dict]:
    """The plan's draw records of the wanted draws, sorted by key, from the dataset's frame records; ValueError when
    two frames of one draw give other scene_draw or storey records."""
    draws = {}
    for rec in records:
        if rec["draw"] not in wanted:
            continue
        entry = {"key": rec["draw"], "scene_draw": rec["scene_draw"], "storeys": rec["storeys"]}
        if draws.setdefault(rec["draw"], entry) != entry:
            raise ValueError(f"draw {rec['draw']}: frame {rec['key']} gives another scene_draw or storeys")
    return [draws[k] for k in sorted(draws)]


def floor_tops() -> list[float]:
    """The floor_top of every storey of the base scene package (scene_pkg.load_scene of paths.SCENE_ID)."""
    pkg = scene_pkg.load_scene(os.path.join(paths.SCENES_DIR, paths.SCENE_ID))
    return [float(s["floor_top"]) for s in pkg.meta["storeys"]]


def camera_storey(pose: dict, floor_tops: list[float]) -> int | None:
    """The storey on which the camera of pose stands: None when pose["h"] is None (a drone pose); else the one storey
    whose floor top lies within HEIGHT_TOL_M of z - h (ValueError naming the 1 mm check when none or several do)."""
    if pose["h"] is None:
        return None
    base = pose["z"] - pose["h"]
    near = [k for k, top in enumerate(floor_tops) if abs(top - base) <= HEIGHT_TOL_M]
    if len(near) != 1:
        raise ValueError(f"z - h = {base!r} lies within 1 mm of {len(near)} floor tops of {floor_tops}, not one")
    return near[0]


# ------------------------------------------------------------------------------------------------ the format

def _number(x) -> bool:
    return isinstance(x, numbers.Real) and not isinstance(x, bool) and math.isfinite(x)


def check_plan(plan) -> None:
    """ValueError naming the first defect of plan against the format of the module docstring: the keys and their
    order, the format string, the scene, plain names, the sha256, draw keys sorted and unique and each draw used,
    frame keys unique and of their source's form, sources and kinds, each dataset frame's draw that of its key, pose
    keys and finite numbers, camera_storey None exactly where h is None, z - h within 1 mm of that storey's floor top
    (camera_storey of the base scene's floor tops) and a finite exposure above 0."""
    if not isinstance(plan, dict) or tuple(plan) != TOP_KEYS:
        raise ValueError(f"a plan holds exactly the keys {TOP_KEYS} in that order, not "
                         f"{tuple(plan) if isinstance(plan, dict) else type(plan).__name__}")
    if plan["format"] != FORMAT:
        raise ValueError(f"format {plan['format']!r}, expected {FORMAT!r}")
    if plan["scene_id"] != paths.SCENE_ID:
        raise ValueError(f"scene {plan['scene_id']!r} is not the base scene {paths.SCENE_ID}")
    for key in ("name", "dataset"):
        if not paths.is_plain(plan[key]):
            raise ValueError(f"{key} {plan[key]!r} is not a plain name")
    if not isinstance(plan["config_sha256"], str) or SHA256.fullmatch(plan["config_sha256"]) is None:
        raise ValueError(f"config_sha256 {plan['config_sha256']!r} is not a sha256")
    draws, frames = plan["draws"], plan["frames"]
    if not isinstance(draws, list) or not draws or not isinstance(frames, list) or not frames:
        raise ValueError("a plan needs a list of draws and a list of frames, neither empty")
    for d in draws:
        _check_draw(d)
    draw_keys = [d["key"] for d in draws]
    if draw_keys != sorted(set(draw_keys)):
        raise ValueError(f"the draw keys {draw_keys} are not sorted and unique")
    tops = floor_tops()
    seen, used = set(), set()
    for f in frames:
        _check_frame(f, draw_keys, tops)
        if f["key"] in seen:
            raise ValueError(f"frame {f['key']} comes twice")
        seen.add(f["key"])
        used.add(f["draw"])
    if used != set(range(len(draws))):
        raise ValueError(f"the draws {sorted(set(range(len(draws))) - used)} have no frame")


def _check_draw(d) -> None:
    if not isinstance(d, dict) or tuple(d) != DRAW_KEYS:
        raise ValueError(f"a draw holds exactly the keys {DRAW_KEYS}: {d!r}"[:300])
    if not isinstance(d["key"], str) or DRAW_KEY.fullmatch(d["key"]) is None:
        raise ValueError(f"draw key {d['key']!r} is not cNNN_dNN")
    if not isinstance(d["scene_draw"], dict) or tuple(d["scene_draw"]) != frame_ref.DRAW_FIELDS:
        raise ValueError(f"draw {d['key']}: scene_draw does not hold exactly {frame_ref.DRAW_FIELDS}")
    if not isinstance(d["storeys"], list) or not d["storeys"] or not all(
            isinstance(s, dict) and tuple(s) == frame_ref.STOREY_FIELDS for s in d["storeys"]):
        raise ValueError(f"draw {d['key']}: storeys must be records of exactly {frame_ref.STOREY_FIELDS}")


def _check_frame(f, draw_keys: list[str], tops: list[float]) -> None:
    if not isinstance(f, dict) or tuple(f) != FRAME_KEYS:
        raise ValueError(f"a frame holds exactly the keys {FRAME_KEYS}: {f!r}"[:300])
    key = f["key"]
    if isinstance(f["draw"], bool) or not isinstance(f["draw"], int) or not 0 <= f["draw"] < len(draw_keys):
        raise ValueError(f"frame {key}: draw {f['draw']!r} is no index into the {len(draw_keys)} draws")
    if f["source"] not in SOURCES:
        raise ValueError(f"frame {key}: source {f['source']!r} is not one of {SOURCES}")
    if f["source"] == "dataset":
        if not isinstance(key, str) or FRAME_KEY.fullmatch(key) is None:
            raise ValueError(f"dataset frame key {key!r} is not cNNN_fNNNN")
        if f["kind"] not in DATASET_KINDS:
            raise ValueError(f"frame {key}: kind {f['kind']!r} is not one of {DATASET_KINDS}")
        if draw_keys[f["draw"]] != _draw_of_key(key):
            raise ValueError(f"frame {key} belongs to draw {_draw_of_key(key)}, not {draw_keys[f['draw']]}")
    else:
        if not isinstance(key, str) or TOUR_KEY.fullmatch(key) is None:
            raise ValueError(f"tour sample key {key!r} is not <tour>-NNNN")
        if f["kind"] not in TOUR_KINDS:
            raise ValueError(f"frame {key}: kind {f['kind']!r} is not one of {TOUR_KINDS}")
    pose = f["pose"]
    if not isinstance(pose, dict) or tuple(pose) != POSE_KEYS:
        raise ValueError(f"frame {key}: pose must hold exactly {POSE_KEYS}")
    if not all(_number(pose[k]) for k in POSE_KEYS if k != "h") or not (pose["h"] is None or _number(pose["h"])):
        raise ValueError(f"frame {key}: a pose value is not a finite number")
    storey = f["camera_storey"]
    if (storey is None) != (pose["h"] is None) or (f["kind"] == "drone") != (storey is None):
        raise ValueError(f"frame {key}: camera_storey {storey!r} with h {pose['h']!r} and kind {f['kind']!r}; drone "
                         f"rows have neither, other rows both")
    if storey is not None:
        if isinstance(storey, bool) or not isinstance(storey, int) or camera_storey(pose, tops) != storey:
            raise ValueError(f"frame {key}: z - h is not within 1 mm of storey {storey!r}'s floor top")
    if not _number(f["exposure"]) or not f["exposure"] > 0:
        raise ValueError(f"frame {key}: exposure {f['exposure']!r} is not a finite number above 0")


# ------------------------------------------------------------------------------------------------ the files

def plan_bytes(plan: dict) -> bytes:
    """The bytes of a plan file: json.dumps(plan, indent=1, allow_nan=False) and a newline, utf-8 (LF only)."""
    return (json.dumps(plan, indent=1, allow_nan=False) + "\n").encode("utf-8")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_new(path: str, data: bytes) -> None:
    """Create the file path with the bytes data (mode "xb", flushed to disk); FileExistsError when it exists."""
    with open(path, "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def write_plan(plan: dict) -> str:
    """Write plan (check_plan first) as PLANS_DIR/<name>.json (plan_bytes) and then <name>.json.sha256 (the hex
    digest and a newline); return the json's path. FileExistsError, before anything is written, when either exists:
    a plan is written once."""
    check_plan(plan)
    data = plan_bytes(plan)
    path = os.path.join(PLANS_DIR, plan["name"] + ".json")
    for target in (path, path + ".sha256"):
        if os.path.lexists(target):
            raise FileExistsError(f"{target} exists; a plan is written once (use a new name)")
    os.makedirs(PLANS_DIR, exist_ok=True)
    write_new(path, data)
    write_new(path + ".sha256", (sha256(data) + "\n").encode("ascii"))
    return path


def plan_path(name_or_path: str) -> str:
    """PLANS_DIR/<name>.json for a plain name, else the absolute path given."""
    return os.path.join(PLANS_DIR, name_or_path + ".json") if paths.is_plain(name_or_path) \
        else os.path.abspath(name_or_path)


def check_in_plans_dir(path: str) -> str:
    """The absolute path when it names a file directly in PLANS_DIR (read at call time, compared in os.path.normcase
    form); PermissionError naming the path otherwise. It works on the strings only and opens nothing."""
    full, folder = os.path.abspath(path), os.path.abspath(PLANS_DIR)
    if os.path.normcase(os.path.dirname(full)) != os.path.normcase(folder):
        raise PermissionError(f"refused: {full} is not a file in the plans folder {folder}, the only place from "
                              f"which a plan is read; nothing opened")
    return full


def read_plan(name_or_path: str) -> dict:
    """The plan of name_or_path (a plain name in PLANS_DIR, or the path of a file directly in PLANS_DIR): any other
    path is refused by check_in_plans_dir (PermissionError naming it) before anything is opened. The plan's bytes must
    have the sha256 that <path>.sha256 holds (FileNotFoundError without one, ValueError naming sha256 otherwise), be
    plan_bytes of their content (ValueError naming the form) and pass check_plan."""
    path = check_in_plans_dir(plan_path(name_or_path))
    with open(path, "rb") as f:
        data = f.read()
    with open(path + ".sha256", "rb") as f:
        digest = f.read().decode("ascii", "replace").strip()
    if SHA256.fullmatch(digest) is None:
        raise ValueError(f"{path}.sha256 does not hold a sha256")
    if sha256(data) != digest:
        raise ValueError(f"{path}: sha256 {sha256(data)} differs from the {digest} of {path}.sha256")
    try:
        plan = json.loads(data.decode("utf-8"))
    except ValueError as e:
        raise ValueError(f"{path}: not valid JSON ({e})") from e
    check_plan(plan)
    if plan_bytes(plan) != data:
        raise ValueError(f"{path}: the bytes are not in plan_bytes' form of their content")
    return plan
