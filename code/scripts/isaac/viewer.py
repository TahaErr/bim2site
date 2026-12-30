"""The viewer on Isaac Sim (M3 Task 15), run in Isaac's Python: it opens the inset stages of a dataset's draws read
only, puts its own camera in them and serves view_server's page on view_server.HOST and PORT, so that the user walks
through the scenes in real time from a browser of the tailnet and switches the site content on and off.

    PYTHONIOENCODING=utf-8 D:/isaac/env/python.exe -B scripts/isaac/viewer.py --dataset gercekci-v2 --variant carryover

Run it from the project root after the GPU check of the Global Constraints, as a background job; stop it with the
page's button "Görüntüleyiciyi kapatın" or by writing STOP_FILE after its start. It stops on its own IDLE_SECONDS
after the last page load or input. Nothing is ever saved: every switch is an edit of the session layer.

The user's limits of 8 Dec 2026 (Task 13's probe) hold: the viewer produces no labelled output, its switches change the
view only, and the look changes by opening the stage again with the look selected in the session layer before the
first update (a live switch of the look crashed the GPU). The object switches are live visibility edits with explicit
values; the floor dirt rebinds the whole slab meshes of site.json's dirt record by explicit targets (the form that kept
every label in the probe's run 5). A scene opens in the realistic look with every added kind and the dirt on; M2's
stages (--milestone m2) open without site controls. One exposure serves every scene (view_server.median_exposure of the
milestone's frames.json).

It imports isaac_app, paths, render_frames and view_server at module level, and pxr and omni.replicator.core inside
functions. It reads the milestone's frames.json, each draw's inset manifest, the base manifest that it names and, from
M3 on, the draw's site.json; it writes nothing but its log lines.

Interface:
- WIDTH, HEIGHT, CAMERA_PATH, OPTION, STOP_FILE, START_POSE, START_DRAW, DEFAULT_LOOK, OPENING, LOOK_CHANGE, BINDING,
  PUMP_SECONDS;
- parse_args(argv) -> argparse.Namespace, prepare(args) -> dict (no Isaac) and row_of(draw, path, label, site) -> dict;
- open_draw(app, row, look, switches) -> dict, close_draw(opened) and render(opened, pose) -> np.ndarray | None;
- apply_kinds(stage, row, wanted) and apply_look(stage, row, look);
- stop_requested(began) -> bool and next_open(plan, current, look, taken) -> dict | None;
- viewer(app, plan) and main(argv) -> int.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

import isaac_app
import paths
import render_frames
import view_server

WIDTH, HEIGHT = 1280, 720
CAMERA_PATH = "/World/ViewerCam"
OPTION = "dlaa"                                 # isaac_app.RGB_OPTIONS: the real-time product with DLAA
STOP_FILE = "D:/isaac/tmp/viewer.stop"
START_POSE = {"x": -22.0, "y": -22.0, "z": 30.0, "yaw_deg": 42.0, "pitch_deg": 16.0, "roll_deg": 0.0}
START_DRAW = "c040_d02"                         # the first scene shown when the dataset has this draw
DEFAULT_LOOK = "realistic"
OPENING = "Sahne açılıyor"
LOOK_CHANGE = "Malzeme görünümü değiştiriliyor; sahne yeniden açılıyor"
BINDING = "material:binding"
PUMP_SECONDS = 5.0                              # while paused, Kit's loop still runs this often (its hang detector)


def parse_args(argv) -> argparse.Namespace:
    """--dataset (one folder name, default gercekci-v2), --milestone (m2 or m3, default m3) and --variant
    (paths.VARIANTS, default carryover; None for m2, whose stages have no variant)."""
    parser = argparse.ArgumentParser(description="The viewer on Isaac Sim (M3 Task 15).")
    parser.add_argument("--dataset", default="gercekci-v2", type=lambda text: paths.folder_name(text, "dataset"))
    parser.add_argument("--milestone", default="m3", choices=("m2", "m3"))
    parser.add_argument("--variant", default="carryover", choices=paths.VARIANTS)
    args = parser.parse_args(argv)
    if args.milestone == "m2":
        args.variant = None
    return args


def row_of(draw: str, path: str, label: str, site) -> dict:
    """A row of the viewer: {"draw", "path" (its inset stage), "label", "kinds" (view_server's switches: each group's
    master switch "group:<group>" with the group's item count, the group's kinds that have items, and "dirt" in the
    added group when site.json's dirt record names slab meshes; every switch on, so that a scene opens with every added
    kind and the dirt on), "paths" ({switch key: scope path, None for the added group's master switch when the group
    has no item but the dirt}), "dirt" (the dirt record's meshes {mesh path: {"off", "on"}}), "looks" (site.json's
    {"path", "set", "values"}) and "choices" (view_server.look_choices)}. A group without items has no scope in the
    site layer (site_usd writes none) and no switch, unless it is the added group and the dirt needs it. For an M2
    stage (site None): no switch, no dirt, looks None and no choice."""
    row = {"draw": draw, "path": path, "label": label, "kinds": [], "paths": {}, "dirt": {}, "looks": None,
           "choices": []}
    if site is None:
        return row
    meshes = site["dirt"]["meshes"]
    for group, record in site["groups"].items():
        kinds = [(kind, entry) for kind, entry in record["kinds"].items() if entry["count"] > 0 and entry["path"]]
        dirt = group == "added" and bool(meshes)
        if not kinds and not dirt:
            continue
        row["kinds"].append({"key": f"group:{group}", "label": record["label"], "group": group, "on": True,
                             "count": sum(entry["count"] for _, entry in kinds)})
        row["paths"][f"group:{group}"] = record["path"] if kinds else None
        for kind, entry in kinds:
            row["kinds"].append({"key": kind, "label": entry["label"], "group": group, "on": True,
                                 "count": entry["count"]})
            row["paths"][kind] = entry["path"]
        if dirt:
            row["kinds"].append({"key": "dirt", "label": site["dirt"]["label"], "group": group, "on": True,
                                 "count": len(meshes)})
    row["dirt"] = {path: dict(pair) for path, pair in meshes.items()}
    row["looks"] = dict(site["looks"])
    row["choices"] = view_server.look_choices(site["looks"]["values"])
    return row


def prepare(args) -> dict:
    """The viewer's plan, without Isaac: {"dataset", "milestone", "variant", "rows" (row_of of each draw that the
    milestone's frames.json lists and whose inset stage and manifest exist, in name order; the stage's base manifest
    must name paths.SCENE_ID), "exposure" (view_server.median_exposure of frames.json's records) and "start" (the row of
    START_DRAW, else 0)}. Folders are listed through os.listdir(paths.check_allowed(...)). ValueError naming the draw
    for a base of another scene, and when no row is left; the OSError, ValueError or KeyError of a missing or broken
    record passes on."""
    milestone, variant = args.milestone, args.variant
    records = paths.read_json(render_frames.frames_path(args.dataset, milestone))["frames"]
    combos = {}
    for rec in records:
        combos.setdefault(rec["draw"], rec["combo"])
    root = paths.run_folder("stages", args.dataset, variant, milestone)
    found = []
    for draw in sorted(os.listdir(paths.check_allowed(root))):
        folder = render_frames.stage_folder(args.dataset, draw, "inset", variant, milestone)
        stage, manifest_path = f"{folder}/stage.usdc", f"{folder}/manifest.json"
        if draw not in combos or not (os.path.isfile(stage) and os.path.isfile(manifest_path)):
            continue
        manifest = paths.read_json(manifest_path)
        scene_id = paths.read_json(manifest["base"]["manifest"]).get("scene_id")
        if scene_id != paths.SCENE_ID:
            raise ValueError(f"{draw}: its stage lies over the base scene {scene_id!r}, not {paths.SCENE_ID}")
        found.append((draw, stage, None if milestone == "m2" else paths.read_json(manifest["site"]["manifest"])))
    if not found:
        raise ValueError(f"no inset stage of {args.dataset} in {root} that frames.json lists")
    labels = view_server.row_labels([combos[draw] for draw, _, _ in found])
    rows = [row_of(draw, stage, label, site) for (draw, stage, site), label in zip(found, labels)]
    return {"dataset": args.dataset, "milestone": milestone, "variant": variant, "rows": rows,
            "exposure": view_server.median_exposure(records),
            "start": next((i for i, row in enumerate(rows) if row["draw"] == START_DRAW), 0)}


def apply_kinds(stage, row: dict, wanted: dict) -> None:
    """The switches wanted ({key: on}) on stage, in the session layer: a group or kind with a scope gets the explicit
    visibility "inherited" when on and "invisible" when off (an opinion is never cleared, as in Task 13's probe), and
    "dirt" rebinds the row's dirt meshes to their "on" material when it and the added group's master switch are on
    (the page lists the dirt in that group), else to their "off" material, by explicit targets. KeyError, before any
    edit, for a key that is not a switch of the row."""
    from pxr import Sdf, Usd, UsdGeom
    unknown = [key for key in wanted if not (key in row["paths"] or (key == "dirt" and row["dirt"]))]
    if unknown:
        raise KeyError(f"{unknown} are not switches of {row['draw']}")
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for key, on in wanted.items():
            if key == "dirt":
                shown = on and wanted.get("group:added", True)
                for path, pair in row["dirt"].items():
                    stage.GetPrimAtPath(path).GetRelationship(BINDING).SetTargets(
                        [Sdf.Path(pair["on" if shown else "off"])])
            elif row["paths"][key] is not None:
                UsdGeom.Imageable(stage.GetPrimAtPath(row["paths"][key])).CreateVisibilityAttr().Set(
                    UsdGeom.Tokens.inherited if on else UsdGeom.Tokens.invisible)


def apply_look(stage, row: dict, look: str) -> None:
    """The look selected in the session layer on the row's looks variant set; ValueError for a look that is not one of
    the row's values. The viewer calls it only before a stage's first update (open_draw)."""
    from pxr import Usd
    looks = row["looks"]
    if looks is None or look not in looks["values"]:
        raise ValueError(f"look {look!r} is not a look of {row['draw']}")
    vset = stage.GetPrimAtPath(looks["path"]).GetVariantSets().GetVariantSet(looks["set"])
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        vset.SetVariantSelection(look)


def open_draw(app, row: dict, look: str, switches: dict) -> dict:
    """row's stage opened read only (render_frames.open_scene, which checks the scene id), with the look (when the row
    has looks) and the switches put in the session layer before the first update; then the viewer's camera with the
    fixed RTX exposure and its real-time product (isaac_app.attach_view_product with OPTION at WIDTH x HEIGHT):
    {"stage", "camera", "product", "annotator"}."""
    stage = render_frames.open_scene(row["path"], paths.SCENE_ID)
    if row["looks"] is not None:
        apply_look(stage, row, look)
    apply_kinds(stage, row, switches)
    app.update()
    camera = isaac_app.make_camera(stage, CAMERA_PATH)
    isaac_app.set_fixed_exposure(camera.GetPrim())
    product, annotator = isaac_app.attach_view_product(CAMERA_PATH, (WIDTH, HEIGHT), isaac_app.RGB_OPTIONS[OPTION])
    return {"stage": stage, "camera": camera, "product": product, "annotator": annotator}


def close_draw(opened) -> None:
    """Detach the annotator and destroy the render product of opened, if any; a failed detach is said and the product
    is destroyed all the same."""
    if not opened:
        return
    try:
        opened["annotator"].detach()
    except Exception as error:                  # a failed detach must not keep the product alive
        isaac_app.say(f"detach failed: {error!r}")
    opened["product"].destroy()


def render(opened: dict, pose: dict):
    """One real-time frame of opened's camera at pose: the HdrColor annotator's array (H, W, 4), or None for an empty
    read."""
    import omni.replicator.core as rep
    isaac_app.set_camera_pose(opened["camera"].GetPrim(), pose)
    rep.orchestrator.step(rt_subframes=1, delta_time=0.0, wait_for_render=True)
    raw = opened["annotator"].get_data(do_array_copy=True)
    hdr = np.asarray(raw.get("data") if isinstance(raw, dict) else raw)
    return hdr if hdr.ndim == 3 and hdr.shape[2] == 4 and hdr.shape[0] > 0 else None


def stop_requested(began: float) -> bool:
    """True when STOP_FILE exists and was modified after began (a time.time() value)."""
    try:
        return os.path.getmtime(STOP_FILE) > began
    except OSError:
        return False


def next_open(plan: dict, current, look: str, taken: dict):
    """The open that the loop makes at this turn, {"index", "look"}, or None: the start row in DEFAULT_LOOK when nothing
    is open (current None), a requested row in the look kept, or the open row again in a requested look (the look
    changes only by opening the stage again). The rows of a plan come from one milestone: an M2 plan opens with the
    look "" and keeps it, since the page cannot ask an M2 row for a look (view_server answers 400)."""
    rows = plan["rows"]
    if current is None:
        index = plan["start"]
        return {"index": index, "look": DEFAULT_LOOK if rows[index]["looks"] else ""}
    index = current if taken["scene"] is None else taken["scene"]
    wanted = look if taken["look"] is None else taken["look"]
    return None if (index, wanted) == (current, look) else {"index": index, "look": wanted}


def viewer(app, plan: dict) -> None:
    """The viewer's session, run in isaac_app.run_session: view_server's page served on HOST and PORT; the rows opened
    as the page asks (next_open; each open puts the held switches and the look in before the first update); the page's
    switches applied live (apply_kinds); a frame rendered, tone-mapped at the exposure and handed to the page whenever
    the page asks for one, and while no frame is asked for, app.update() every PUMP_SECONDS, since Isaac's app ends a
    process whose main loop stalls for 120 s (its hang detector). It ends on the page's stop, STOP_FILE, IDLE_SECONDS
    without input, or an error (an open's refusal, view_server.EMPTY_STOP empty reads), and always shuts the server
    down and closes the product."""
    rows = plan["rows"]
    shared = view_server.Shared([row["label"] for row in rows], plan["start"])
    server = view_server.start_server(shared, view_server.PAGE.encode("utf-8"))
    isaac_app.say(f"serving http://{view_server.HOST}:{view_server.PORT}/ with {len(rows)} scenes")
    exposure, reads = view_server.Exposure(plan["exposure"]), view_server.Reads()
    began = time.time()
    opened, current, look, pose, last = None, None, "", dict(START_POSE), time.monotonic()
    pumped = last
    try:
        while True:
            if stop_requested(began):
                isaac_app.say("stop file found")
                break
            now = time.monotonic()
            taken = shared.take(now)
            if taken["stop"]:
                isaac_app.say("the page stopped the viewer")
                break
            if taken["idle"] > view_server.IDLE_SECONDS:
                isaac_app.say(f"no input for {view_server.IDLE_SECONDS} s")
                break
            step = next_open(plan, current, look, taken)
            if step is not None:
                shared.set(message=OPENING if step["index"] != current else LOOK_CHANGE)
                close_draw(opened)
                opened = None
                row, began_open = rows[step["index"]], time.perf_counter()
                opened = open_draw(app, row, step["look"], shared.switches_for(row["kinds"]))
                current, look = step["index"], step["look"]
                shared.opened(current, row["kinds"], row["choices"], look)
                exposure.opened()
                isaac_app.say(f"opened scene {current + 1} ({look or 'no look switch'}) in "
                              f"{isaac_app.seconds(began_open)} s")
                last = pumped = time.monotonic()
                continue
            if taken["switches"] is not None:
                apply_kinds(opened["stage"], rows[current], taken["switches"])
            if taken["reset"]:
                pose = dict(START_POSE)
            dt, last = min(now - last, 0.25), now
            pose = view_server.moved(pose, taken["keys"], taken["fast"], taken["dx"], taken["dy"], dt)
            if not taken["watching"]:
                if now - pumped >= PUMP_SECONDS:  # Kit's hang detector ends a process whose main loop stalls
                    app.update()
                    pumped = time.monotonic()
                time.sleep(0.1)
                continue
            if not taken["wanted"]:
                time.sleep(0.005)
                continue
            hdr, pumped = render(opened, pose), time.monotonic()
            if hdr is None:
                message = reads.empty()
                if message:
                    shared.set(message=message)
                time.sleep(0.01)
                continue
            if reads.good():
                shared.set(message="")
            value = exposure.update(view_server.log_average(hdr), taken["auto"])
            shared.set(exposure=value)
            shared.put_frame(view_server.to_jpeg(hdr, value), time.monotonic())
    finally:
        server.shutdown()
        server.server_close()
        close_draw(opened)
        isaac_app.say("viewer stopped")


def main(argv=None) -> int:
    """parse_args, prepare (no Isaac; a missing or refused record prints a STOP line and returns 1), then viewer in an
    Isaac session (isaac_app.run_session with launch_config(WIDTH, HEIGHT)) after sys.argv is cut to the script's name,
    since SimulationApp hands sys.argv on to Kit."""
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        plan = prepare(args)
    except (OSError, ValueError, KeyError) as error:
        isaac_app.say(isaac_app.stop_line(None, f"the viewer has no scene to show: {error}"))
        return 1
    isaac_app.say(f"{len(plan['rows'])} scenes of {args.dataset} ({args.milestone}, variant {args.variant}), "
                  f"exposure {plan['exposure']:.4f}")
    sys.argv = sys.argv[:1]
    return isaac_app.run_session(lambda app: viewer(app, plan), isaac_app.launch_config(WIDTH, HEIGHT))


if __name__ == "__main__":
    sys.exit(main())
