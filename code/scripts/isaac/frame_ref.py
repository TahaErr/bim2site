"""The reference frame lists of M1, M2 and M3: frames of a browser base dataset, which Isaac Sim renders again.

A browser dataset (work/out/cmp728/sim3d/datasets/<name>, CONTRACT.md) holds config.json and, per frame, the folder
frames/c%03d/f%04d with rgb.jpg, sem.png, inst.png, depth.png and meta.json; the server writes a frame into a
temporary folder (f%04d.<random>.tmp) and renames it once it is complete.

confirm_base_dataset reads config.json only: a "replay" key or the twin scene TWIN_SCENE_ID raises PermissionError and
any other scene than SCENE_ID raises ValueError; only then does the folder go into paths.CONFIRMED, which opens the
rest of it to paths.check_allowed. iter_frames, the walk of both lists, confirms the dataset first, then walks the
finished frame folders (c and 3 or more digits, f and 4 or more digits, while datagen_post._frames takes exactly 3 and
4 digits) in sorted order and reads each meta.json, never an image. Every frame, kept or not, must name the scene
SCENE_ID, have no "replay" key and have the browser's intrinsics (camera.check_intrinsics).

M1's list (select_frames) keeps the frames where all_concrete holds: exactly six storey records, each in the state
"concrete", so that all 934 elements of the base scene exist as bare bodies, as in M1's USD. M2's list (select_draws)
keeps every frame of the scene draws in M2_DRAWS. The page draws the scene (its states, fronts, seeds, sun and clutter)
once per DRAW_EVERY frames, and draw_key names a frame's draw by its combination and draw numbers, as in "c052_d09".
select_draws requires every frame's meta.json to give the combination and frame numbers of its folder names and the
draw frame // DRAW_EVERY. M2_DRAWS holds the ten draws of c000, whose 50 frames are M1's list, and 14 draws that hold
15 frames chosen so that every storey state, every element state, the ceiling formwork and the page's props appear in
each camera mode. An M2 record adds the draw's settings and the frame's exposure to M1's record and counts the page's
props apart from the clutter; it copies no storey name (storeys[].name, camera.storey_name). M3's list (M3_DRAWS: M2's
draws, c022_d02 and c040_d02) adds to each M2 record "site", the frame's site content records (the instance records of
kind clutter in meta.json's order, each as {id, clutter_kind, subkind, storey, obb, plan, box, pixels}).

main() writes a list as work/out/isaac/<milestone>/<name>/frames.json, appends a line to LOG.md and prints a summary:

    PYTHONIOENCODING=utf-8 python -B scripts/isaac/frame_ref.py --dataset gercekci-v2
    PYTHONIOENCODING=utf-8 python -B scripts/isaac/frame_ref.py --dataset gercekci-v2 --milestone m2
    PYTHONIOENCODING=utf-8 python -B scripts/isaac/frame_ref.py --dataset gercekci-v2 --milestone m3

Outputs are never overwritten: a frames.json with the same content is left as it is, and one with other content stops
the run with the rename instruction (paths.rename_text) for M1's folder or for the M2 or M3 frames.json itself; M2's
and M3's stops also name the outputs made from their lists (the stages, raw and encoded frames on D: and the reports).
_write_list, the write tail, serves state_check.py too. Every path is passed
through paths.check_allowed before it is read or listed, and the output folder is made by paths.make_folder. Besides
the standard library, the module imports numpy, paths and camera (croprule, no pxr).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import os
import platform
import re
from collections.abc import Iterable, Iterator

import numpy as np

import camera
import paths

FILES = ("rgb.jpg", "sem.png", "inst.png", "depth.png")   # a frame's image files, as meta.json's "files" names them
STOREYS = 6                                    # storey records of a frame of the base scene
CLUTTER_KINDS = ("clutter", "prop")            # M1's clutter: the instances that are not elements of the scene
MODES = ("target", "walk", "drone")            # the browser's camera modes, in the summary's order
COMBO = re.compile(r"c[0-9]{3,}")              # finished folders; datagen_post._frames takes exactly 3 and 4 digits
FRAME = re.compile(r"f[0-9]{4,}")
DRAW_EVERY = 5                                 # frames per scene draw (DATAGEN_DESIGN.md): draw = frame // DRAW_EVERY
# M2's scene draws: the ten of c000 (M1's 50 frames) and the 14 that hold the 15 frames chosen per camera mode
M2_DRAWS = ("c000_d00", "c000_d01", "c000_d02", "c000_d03", "c000_d04", "c000_d05", "c000_d06", "c000_d07",
            "c000_d08", "c000_d09", "c003_d05", "c029_d03", "c039_d04", "c052_d02", "c052_d09", "c054_d01",
            "c058_d03", "c062_d01", "c067_d06", "c070_d05", "c072_d05", "c072_d07", "c073_d03", "c073_d09")
# M3's scene draws: M2's and two that show bucket, cable reel, debris, wheelbarrow and a worker large in drone views
M3_DRAWS = M2_DRAWS + ("c022_d02", "c040_d02")
SITE_FIELDS = ("id", "clutter_kind", "subkind", "storey", "obb", "plan", "box", "pixels")   # of an M3 site record
STOREY_FIELDS = ("index", "state", "slab_above", "floor", "mixed")     # an M2 record's storey fields: no name
DRAW_FIELDS = ("seeds", "sun_elevation", "sun_azimuth", "clutter_density", "requested", "mixed")   # of scene_draw
CODE_FILES = ("frame_ref.py", "camera.py", "paths.py")    # this module and the scripts/isaac modules it imports


def confirm_base_dataset(folder: str) -> dict:
    """The content of folder/config.json, the only file of the dataset it reads, once the dataset is confirmed as a
    base dataset: PermissionError for a "replay" key or the scene TWIN_SCENE_ID, ValueError for any other scene than
    SCENE_ID and for a config.json that is not a JSON object. Only on success does the folder (absolute) go into
    paths.CONFIRMED, so that paths.check_allowed accepts the rest of it."""
    folder = os.path.abspath(folder)
    path = os.path.join(folder, "config.json")
    config = paths.read_json(path)
    _require_base(config, path)
    paths.CONFIRMED.add(folder)
    return config


def all_concrete(meta: dict) -> bool:
    """True when meta.json has exactly STOREYS storey records and each one is in the state "concrete": then all 934
    elements of the base scene exist as bare bodies."""
    storeys = meta.get("storeys")
    return (isinstance(storeys, list) and len(storeys) == STOREYS
            and all(isinstance(s, dict) and s.get("state") == "concrete" for s in storeys))


def draw_key(meta: dict) -> str:
    """The key of a frame's scene draw, as in "c052_d09", from meta.json's top-level combo and draw: KeyError when one
    is missing, ValueError when one is a bool or not a whole number >= 0."""
    combo, draw = meta["combo"], meta["draw"]
    if not all(isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in (combo, draw)):
        raise ValueError(f"combo {combo!r} and draw {draw!r} are not both whole numbers >= 0")
    return f"c{combo:03d}_d{draw:02d}"


def iter_frames(folder: str) -> Iterator[tuple[str, str, str, dict]]:
    """The dataset's finished frames in key order, each as (its combination folder's name, its frame folder's name, the
    frame folder's absolute path, the content of its meta.json). It calls confirm_base_dataset first (nothing else of
    the dataset is read before), walks frames/c*/f*/ (finished folders only: COMBO and FRAME), skips folders without
    meta.json and checks every meta.json (_checked_meta) before it yields the frame."""
    confirm_base_dataset(folder)
    frames_dir = os.path.join(os.path.abspath(folder), "frames")
    for combo_name in _folders(frames_dir, COMBO):
        combo_dir = os.path.join(frames_dir, combo_name)
        for frame_name in _folders(combo_dir, FRAME):
            frame_dir = os.path.join(combo_dir, frame_name)
            meta_path = os.path.join(frame_dir, "meta.json")
            if os.path.isfile(meta_path):
                yield combo_name, frame_name, frame_dir, _checked_meta(meta_path)


def select_frames(folder: str) -> list[dict]:
    """M1's records: those of the dataset's all-concrete frames in key order. The walk (iter_frames) confirms the
    dataset first and checks every meta.json; a frame is kept when all_concrete holds.

    A record is {"dataset" (the folder's name), "combo", "frame" (the numbers in the folder names), "key"
    ("c000_f0003"), "mode", "pose" (meta.json's camera pose), "files": {name: [absolute path, sha256 from meta.json's
    "files"]} for rgb.jpg, sem.png, inst.png and depth.png, "clutter_pixels" (the pixels of the instances of kind
    clutter or prop), "element_pixels" (those of kind element)}."""
    dataset = os.path.basename(os.path.abspath(folder))
    return [_record(dataset, combo_name, frame_name, frame_dir, meta)
            for combo_name, frame_name, frame_dir, meta in iter_frames(folder) if all_concrete(meta)]


def select_draws(folder: str, draws: Iterable[str], site: bool = False) -> list[dict]:
    """M2's records: those of every frame of the scene draws named in draws (keys as draw_key gives them), in key
    order; with site, M3's records, each with its "site" list. The walk (iter_frames) confirms the dataset first and
    checks every meta.json, and _draw_of checks every frame's combination, frame and draw numbers; ValueError naming
    each draw in draws that has no frame, and TypeError for draws given as one string.

    A record is select_frames' record with "clutter_pixels" counting the instances of kind clutter only, followed by
    "draw" (draw_key), "prop_pixels" (the pixels of the instances of kind prop, the page's shoring props), "exposure"
    (camera.exposure), "storeys" (the STOREY_FIELDS of each storey record, never its name) and "scene_draw" (the
    DRAW_FIELDS of meta.json's scene_draw)."""
    if isinstance(draws, str):
        raise TypeError(f"draws must be draw keys, not one string ({draws!r})")
    wanted = set(draws)
    dataset = os.path.basename(os.path.abspath(folder))
    records = []
    for combo_name, frame_name, frame_dir, meta in iter_frames(folder):
        draw = _draw_of(combo_name, frame_name, frame_dir, meta)
        if draw in wanted:
            records.append(_draw_record(dataset, combo_name, frame_name, frame_dir, meta, draw, site))
    missing = sorted(wanted - {r["draw"] for r in records})
    if missing:
        raise ValueError(f"{dataset}: no frame of the draws {', '.join(missing)}")
    return records


def _require_base(content, path: str) -> None:
    """Refuse a config.json or meta.json that is not of the base scene: PermissionError for a "replay" key (a replay
    dataset is not read beyond its config.json) or the scene TWIN_SCENE_ID (never opened), ValueError for content that
    is not a JSON object or names any other scene than SCENE_ID."""
    if not isinstance(content, dict):
        raise ValueError(f"{path}: not a JSON object")
    if "replay" in content:
        raise PermissionError(f"{path}: has a \"replay\" key; only base datasets are read beyond config.json")
    scene = content.get("scene")
    if scene == paths.TWIN_SCENE_ID:
        raise PermissionError(f"{path}: names the twin scene {scene}, which is never opened")
    if scene != paths.SCENE_ID:
        raise ValueError(f"{path}: scene {scene!r} is not the base scene {paths.SCENE_ID}")


def _checked_meta(path: str) -> dict:
    """The content of a frame's meta.json once it passes the checks of every frame: _require_base, and
    camera.check_intrinsics of its camera intrinsics (ValueError). Every message names the file."""
    meta = paths.read_json(path)
    _require_base(meta, path)
    cam = meta.get("camera")
    try:
        camera.check_intrinsics(cam.get("intrinsics") if isinstance(cam, dict) else None)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from e
    return meta


def _draw_of(combo_name: str, frame_name: str, frame_dir: str, meta: dict) -> str:
    """draw_key(meta) once meta.json's combo and frame are the numbers in the folder names combo_name and frame_name
    and its draw is that frame // DRAW_EVERY; ValueError naming the meta.json otherwise, also for a combo, frame or
    draw that is missing or malformed (a frame that is no int, such as 7.0 or true, included)."""
    path = os.path.join(frame_dir, "meta.json")
    try:
        draw, given = draw_key(meta), (meta["combo"], meta["frame"], meta["draw"])
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"{path}: a missing or malformed combo, frame or draw ({e!r})") from e
    if not isinstance(given[1], int) or isinstance(given[1], bool):
        raise ValueError(f"{path}: the frame number {given[1]!r} is no int")
    frame = int(frame_name[1:])
    expected = (int(combo_name[1:]), frame, frame // DRAW_EVERY)
    if given != expected:
        raise ValueError(f"{path}: combo, frame and draw {given} are not {expected}, as its folder names give them")
    return draw


def _record(dataset: str, combo_name: str, frame_name: str, frame_dir: str, meta: dict,
            clutter_kinds: tuple[str, ...] = CLUTTER_KINDS) -> dict:
    """select_frames' record of a kept frame, its clutter_pixels counting the instances whose kind is in
    clutter_kinds; ValueError naming its meta.json when a field it takes is missing or malformed."""
    try:
        pixels = [(inst["kind"], inst["pixels"]) for inst in meta["instances"]]
        return {"dataset": dataset, "combo": int(combo_name[1:]), "frame": int(frame_name[1:]),
                "key": f"{combo_name}_{frame_name}", "mode": meta["mode"], "pose": meta["camera"]["pose"],
                "files": {name: [os.path.join(frame_dir, name), meta["files"][name]] for name in FILES},
                "clutter_pixels": sum(n for kind, n in pixels if kind in clutter_kinds),
                "element_pixels": sum(n for kind, n in pixels if kind == "element")}
    except (KeyError, TypeError) as e:
        raise _field_error(frame_dir, e) from e


def _field_error(frame_dir: str, e: Exception) -> ValueError:
    """The ValueError of a missing or malformed field of the frame's meta.json, naming the file."""
    return ValueError(f"{os.path.join(frame_dir, 'meta.json')}: a missing or malformed field ({e!r})")


def _draw_record(dataset: str, combo_name: str, frame_name: str, frame_dir: str, meta: dict, draw: str,
                 site: bool = False) -> dict:
    """select_draws' record of a kept frame of the draw draw, as select_draws says, with "site" when site is true;
    ValueError naming its meta.json when a field it takes is missing or malformed."""
    record = _record(dataset, combo_name, frame_name, frame_dir, meta, clutter_kinds=("clutter",))
    try:
        scene_draw = meta["scene_draw"]
        record.update(draw=draw,
                      prop_pixels=sum(inst["pixels"] for inst in meta["instances"] if inst["kind"] == "prop"),
                      exposure=meta["camera"]["exposure"],
                      storeys=[{field: s[field] for field in STOREY_FIELDS} for s in meta["storeys"]],
                      scene_draw={field: scene_draw[field] for field in DRAW_FIELDS})
        if site:
            record["site"] = [{field: inst[field] for field in SITE_FIELDS} for inst in meta["instances"]
                              if inst["kind"] == "clutter"]
    except (KeyError, TypeError) as e:
        raise _field_error(frame_dir, e) from e
    return record


def _folders(folder: str, pattern: re.Pattern) -> list[str]:
    """The sorted names of folder's sub-folders that pattern matches in full; the listing passes
    paths.check_allowed."""
    return sorted(name for name in os.listdir(paths.check_allowed(folder))
                  if pattern.fullmatch(name) and os.path.isdir(os.path.join(folder, name)))


def _modes(records: list[dict]) -> dict[str, int]:
    """{camera mode: number of records}: the MODES first, each even when 0, then any other mode, sorted."""
    modes = collections.Counter(r["mode"] for r in records)
    return {mode: modes[mode] for mode in list(MODES) + sorted(set(modes) - set(MODES))}


def _mode_text(modes: dict[str, int]) -> str:
    """'target T, walk W, drone D' and any other mode, as _modes orders them."""
    return ", ".join(f"{mode} {n}" for mode, n in modes.items())


def _summary(name: str, records: list[dict]) -> str:
    """'<name>: N frames (target T, walk W, drone D), K without clutter in view'; any other mode follows, sorted."""
    clear = sum(r["clutter_pixels"] == 0 for r in records)
    return f"{name}: {len(records)} frames ({_mode_text(_modes(records))}), {clear} without clutter in view"


def _config_sha(folder: str) -> str:
    """The sha256 of the dataset's config.json bytes."""
    return hashlib.sha256(paths.read_bytes(os.path.join(folder, "config.json"))).hexdigest()


def _write_list(out_path: str, content: dict, summary: str, rename: str, log: str, what: str = "list") -> None:
    """Write content (paths.json_bytes) to the new file out_path, in a folder made by paths.make_folder, append log to
    LOG.md with paths.log_line and print summary. An existing out_path is never written: with the same bytes, summary
    is printed with a line that says so and nothing is logged; with other bytes, the run stops with
    "<out_path> holds another <what>; <rename>". what names the content ("list" here, "record" for state_check)."""
    data = paths.json_bytes(content)
    if os.path.exists(out_path):
        if paths.read_bytes(out_path) != data:
            raise SystemExit(f"{paths.shown(out_path)} holds another {what}; {rename}")
        print(summary)
        print(f"{paths.shown(out_path)} already holds this {what}; left as it is")
        return
    paths.make_folder(os.path.dirname(out_path))
    paths.write_new(out_path, data)
    paths.log_line(log)
    print(summary)


def _write_m1(name: str) -> None:
    """main's M1 list: OUT_DIR/m1/<name>/frames.json = {"dataset", "scene", "config_sha256" (of config.json's bytes),
    "frames": select_frames' records}. A dataset without an all-concrete frame stops the run before anything is
    written, and another list in frames.json stops it with the rename instruction for its folder."""
    folder = os.path.join(paths.DATASETS_DIR, name)
    records = select_frames(folder)                     # confirms the dataset before any frame is read
    if not records:
        raise SystemExit(f"{name}: no all-concrete frame; nothing written")
    config_sha = _config_sha(folder)
    out_path = os.path.join(paths.milestone_out("m1"), name, "frames.json")
    summary = _summary(name, records)
    _write_list(out_path, {"dataset": name, "scene": paths.SCENE_ID, "config_sha256": config_sha, "frames": records},
                summary, paths.rename_text(paths.shown(os.path.dirname(out_path))),
                f"Reference frame list (frame_ref.py): {summary}. Record: {paths.shown(out_path)} "
                f"(config.json sha256 {config_sha[:16]}).")


def _write_m2(name: str) -> None:
    """main's M2 list: OUT_DIR/m2/<name>/frames.json = {"dataset", "scene", "config_sha256" (of config.json's bytes),
    "frames": select_draws' records of M2_DRAWS, "draws" (their keys in the list's order), "counts" {"frames",
    "draws", and the frames per camera mode as _modes gives them}, "code" (paths.code_hashes of CODE_FILES),
    "versions" {"python", "numpy"}}. Another list in frames.json stops the run with the rename instruction for that
    file and the outputs made from it: the stages, raw and encoded frames in ISX_OUT/m2 and the report beside it."""
    _write_draws(name, "m2")


def _write_draws(name: str, milestone: str) -> None:
    """main's M2 or M3 list of every frame of M2_DRAWS or M3_DRAWS (_write_m2 and _write_m3 say what each holds)."""
    folder = os.path.join(paths.DATASETS_DIR, name)
    m3 = milestone == "m3"
    records = select_draws(folder, M3_DRAWS if m3 else M2_DRAWS, site=m3)   # confirms the dataset first
    config_sha = _config_sha(folder)
    draws = list(dict.fromkeys(r["draw"] for r in records))
    modes = _modes(records)
    content = {"dataset": name, "scene": paths.SCENE_ID, "config_sha256": config_sha, "frames": records,
               "draws": draws, "counts": {"frames": len(records), "draws": len(draws), **modes},
               "code": paths.code_hashes(*CODE_FILES),
               "versions": {"python": platform.python_version(), "numpy": np.__version__}}
    if m3:
        out_path = paths.frames_json(name)
        made = [paths.run_folder(kind, name, v) for v in paths.VARIANTS for kind in paths.RUN_KINDS]
        made += [paths.shown(paths.report_folder(name, v)) for v in paths.VARIANTS]
    else:
        out_path = os.path.join(paths.milestone_out("m2"), name, "frames.json")
        made = [paths.run_folder(kind, name, None, "m2") for kind in paths.RUN_KINDS]
        made.append(paths.shown(os.path.join(os.path.dirname(out_path), "report")))
    held = [f"{n} {mode}" for mode, n in modes.items()]
    site = (f", each with its site content records ({sum(len(r['site']) for r in records)} in all)" if m3 else "")
    _write_list(out_path, content, f"{name}: {len(records)} frames in {len(draws)} draws ({_mode_text(modes)})",
                f"{paths.rename_text(paths.shown(out_path))}; the outputs made from it are "
                f"{', '.join(made[:-1])} and {made[-1]}",
                f"The {milestone.upper()} reference frame list (frame_ref.py) took every frame of {len(draws)} scene "
                f"draws of {name} and was written to {paths.shown(out_path)} (config.json sha256 {config_sha[:16]}). "
                f"It held {', '.join(held[:-1])} and {held[-1]} frames, {len(records)} in all{site}.")


def _write_m3(name: str) -> None:
    """main's M3 list: paths.frames_json(name) = OUT_DIR/m3/<name>/frames.json, M2's list with the draws M3_DRAWS
    and each frame's "site" list. Another list in frames.json stops the run with the rename instruction for that file
    and the outputs made from it: the stages, raw and encoded frames of both variants in ISX_OUT/m3 and their
    reports."""
    _write_draws(name, "m3")


def main(argv: list[str] | None = None) -> None:
    """Write the reference frame list of --dataset for --milestone (m1 by default) as
    OUT_DIR/<milestone>/<name>/frames.json, append a line to LOG.md with paths.log_line and print a summary line;
    _write_m1 and _write_m2 say what each list holds. A frames.json with the same content is left as it is (the
    summary is printed, nothing is logged); one with other content stops the run with the rename instruction."""
    ap = argparse.ArgumentParser(description="Write the reference frame list of a base dataset, the frames that Isaac "
                                             "Sim renders again, to work/out/isaac/<milestone>/<dataset>/frames.json.")
    ap.add_argument("--dataset", required=True, type=lambda text: paths.folder_name(text, "dataset"),
                    help="a dataset folder in work/out/cmp728/sim3d/datasets, e.g. gercekci-v2")
    ap.add_argument("--milestone", choices=("m1", "m2", "m3"), default="m1",
                    help="m1 (the default): the all-concrete frames; m2: every frame of the scene draws M2_DRAWS; "
                         "m3: every frame of M3_DRAWS with its site content records")
    args = ap.parse_args(argv)
    {"m1": _write_m1, "m2": _write_m2, "m3": _write_m3}[args.milestone](args.dataset)


if __name__ == "__main__":
    main()
