"""The dataset check of the construction states, props and site content: every frame record of a browser base dataset
against the Python port of the states (states.py), the page's props (parts.py) and the site content (clutter.py),
without a render.

A frame record (meta.json, CONTRACT.md) gives the states that the page drew: storeys[k] {state, slab_above, floor,
mixed}, scene_draw {requested, mixed, seeds, clutter_density}, and one instance record per instance with at least one
pixel, of kind element (a scene element), prop (one of the page's shoring props) or clutter (an item of site content).
check_frame rebuilds the draw's states as states.effective_for_draw(pkg.elements, n, scene_draw.requested, the storey
records' mixed settings, scene_draw.seeds.geometry), n being the number of storey records, takes the page's layout of
the draw from clutter.page_layout (cached per draw key in layouts), and counts by the keys of MISMATCHES the records
that differ from the port:

- resolve: a storey record whose state, slab_above or floor is not the port's;
- mixed: a storey record whose mixed settings are not scene_draw.mixed[k], those that the page applied (a null
  scene_draw.mixed, or one whose length is not n, holds none);
- element_state: an element record whose state is not states.instance_state, or whose id is no element of the scene;
- storey_state: an element record whose storey_state is not the port's state of the element's storey (None one past
  the last storey);
- open_faces: an element record whose open_faces is not states.open_faces_of as a list for a column or wall, or not
  None for any other element;
- prop_id: a prop record whose id lies outside [E, E + P), with E = len(pkg.elements) and P the number of the draw's
  page props (page_layout's, as parts.draw_parts numbers them; P = 0 when the draw has no formwork_deck storey);
- prop_plan: a prop record whose plan [x, y] lies more than PLAN_TOLERANCE m from the (x, y) of the prop with its id;
- clutter_id: a site content record whose id is below E + P, where the page's site content ids start;
- clutter_missing: a site content record whose id is no item of the port's layout;
- clutter_kind, clutter_subkind, clutter_storey, clutter_group, clutter_storey_state, clutter_plan and clutter_obb:
  a site content record whose clutter_kind, subkind, storey, group (the item's id), storey_state (the port's state of
  the item's storey, None one past the last storey), plan ([cx, cy] of the item's obb) or obb differs from the port's
  item of its id; plan and the obb's cx and cy compare exactly, its ux, uy, a and b within OBB_TOLERANCE (the
  browser's V8 and node's differ by a last bit there).

main() checks every finished frame of --dataset, writes work/out/isaac/m3/<dataset>/state_check.json = {"dataset",
"scene", "config_sha256" (of config.json's bytes), "combinations_equal", "frames", "instances" {element, prop,
clutter}, "mismatches" {the keys of MISMATCHES}, "code", "versions"}, appends a line to LOG.md and prints
`<dataset>: <F> frames, <I> instances checked, <M> mismatches`:

    PYTHONIOENCODING=utf-8 python -B scripts/isaac/state_check.py --dataset gercekci-v2

It reads the dataset through frame_ref's guarded functions only: confirm_base_dataset first, then frame_ref.iter_frames
(the walk of finished frames, each meta.json checked), never an image. Only counts are kept: a mismatch is counted and
never printed with its values, and no storey name (storeys[].name, camera.storey_name) is read into the record.
combinations_equal says whether states.enumerate_combinations(n, list) equals config.json's combinations, order
included, with n and list from config.json (combination_spec). code holds the hashes (paths.code_hashes) of
CODE_FILES, this module and every scripts/isaac module that it imports, directly or through another module; versions
names python and numpy. Outputs are never overwritten: frame_ref._write_list leaves a state_check.json with the same
content as it is and stops the run on one with other content with the instruction to rename that file
(paths.rename_text), not its folder, which holds the other records of the dataset. Besides the standard library and
numpy, the module imports paths, frame_ref (with camera), scene_pkg, states, parts, jsnum and clutter (no pxr).
"""
from __future__ import annotations

import argparse
import collections
import math
import numbers
import os
import platform

import numpy as np

import clutter
import frame_ref
import jsnum
import paths
import scene_pkg
import states

KINDS = ("element", "prop", "clutter")         # the kinds of instance records (datagen_run.js describeInstances)
MISMATCHES = ("resolve", "mixed", "element_state", "storey_state", "open_faces", "prop_id", "prop_plan", "clutter_id",
              "clutter_missing", "clutter_kind", "clutter_subkind", "clutter_storey", "clutter_group",
              "clutter_storey_state", "clutter_plan", "clutter_obb")
PLAN_TOLERANCE = 1e-6                          # metres between a prop record's plan and the port's prop
OBB_TOLERANCE = 1e-12                          # on a site content record's obb ux, uy, a and b
CODE_FILES = ("state_check.py", "clutter.py", "states.py", "parts.py", "jsnum.py", "scene_pkg.py", "frame_ref.py",
              "camera.py", "paths.py")


def check_frame(pkg, meta: dict, layouts: dict) -> collections.Counter:
    """The mismatches of one frame record (meta.json's content) against the port on the scene package pkg, counted by
    the keys of MISMATCHES as the module docstring says; an empty Counter when the record matches. pkg is a
    scene_pkg.ScenePackage or any object with its elements (pkg.elements[i] has the id i, as load_scene checks),
    meta["storeys"], meta["start"], bounds_min and bounds_max. layouts caches the clutter.page_layout of each draw key
    (frame_ref.draw_key) and is filled here. ValueError for a frame that cannot be checked: a number of storey records
    other than the scene's storeys, or an instance kind outside KINDS; KeyError or TypeError for a missing or malformed
    field."""
    storeys, draw = meta["storeys"], meta["scene_draw"]
    n = len(storeys)
    if n != len(pkg.meta["storeys"]):
        raise ValueError(f"the frame has {n} storey records and the scene {len(pkg.meta['storeys'])} storeys")
    eff = states.effective_for_draw(pkg.elements, n, draw["requested"], [s["mixed"] for s in storeys],
                                    draw["seeds"]["geometry"])
    out = collections.Counter()
    given = draw["mixed"]
    listed = isinstance(given, list) and len(given) == n
    for k, s in enumerate(storeys):
        if (s["state"], s["slab_above"], s["floor"]) != (eff.state[k], eff.slab_above[k], eff.floor[k]):
            out["resolve"] += 1
        if s["mixed"] != (given[k] if listed else None):
            out["mixed"] += 1
    key = frame_ref.draw_key(meta)
    if key not in layouts:
        layouts[key] = clutter.page_layout(pkg, eff, draw)
    page = layouts[key]
    props = [p for _, p in page.props]
    items = {it["id"]: it for it in page.layout.items}
    first = len(pkg.elements)                  # the first prop id; the site content ids start at first + len(props)
    for inst in meta["instances"]:
        kind, i = inst["kind"], inst["id"]
        if kind == "element":
            _check_element(_element(pkg, i), inst, eff, out)
        elif kind == "prop":
            if not (_whole(i) and first <= i < first + len(props)):
                out["prop_id"] += 1
            elif not _near(inst["plan"], props[i - first]):
                out["prop_plan"] += 1
        elif kind == "clutter":
            if not (_whole(i) and i >= first + len(props)):
                out["clutter_id"] += 1
            else:
                _check_site(items.get(i), inst, eff, out)
        else:
            raise ValueError("an instance record whose kind is not element, prop or clutter")
    return out


def combination_spec(config: dict) -> tuple[int, str]:
    """(n, list): config.json's chosen storeys [lo, hi] give n = hi - lo + 1 and its "list" names the list of
    combinations; ValueError for a config without them (chosen two whole numbers lo <= hi, list a string)."""
    chosen, name = config.get("chosen"), config.get("list")
    if not (isinstance(chosen, list) and len(chosen) == 2 and all(_whole(v) for v in chosen)
            and chosen[0] <= chosen[1] and isinstance(name, str)):
        raise ValueError("config.json has no chosen storeys [lo, hi] or no list name of its combinations")
    return chosen[1] - chosen[0] + 1, name


def combinations_equal(config: dict) -> bool:
    """Whether config.json's combinations equal states.enumerate_combinations(n, list) of combination_spec(config),
    order included; ValueError from combination_spec."""
    n, name = combination_spec(config)
    port = states.enumerate_combinations(n, name)
    return config.get("combinations") == [list(c) for c in port]


def _element(pkg, i):
    """The scene element with the id i, or None when i is no index of pkg.elements."""
    return pkg.elements[i] if _whole(i) and 0 <= i < len(pkg.elements) else None


def _check_element(el, inst: dict, eff: states.Effective, out: collections.Counter) -> None:
    """Count in out the mismatches of the element record inst against the port's element el: its state, its
    storey_state and its open_faces. A record whose id is no element of the scene (el None) counts once, under
    element_state."""
    if el is None:
        out["element_state"] += 1
        return
    if inst["state"] != states.instance_state(el, eff):
        out["element_state"] += 1
    if inst["storey_state"] != jsnum.at(eff.state, el.storey):
        out["storey_state"] += 1
    faces = list(states.open_faces_of(el, eff)) if states.is_vertical(el) else None
    if inst["open_faces"] != faces:
        out["open_faces"] += 1


def _check_site(item, inst: dict, eff: states.Effective, out: collections.Counter) -> None:
    """Count in out the mismatches of the site content record inst against the port's item of its id (None when the
    port has no such item: clutter_missing once)."""
    if item is None:
        out["clutter_missing"] += 1
        return
    o = item["obb"]
    for key, value, port in (("clutter_kind", inst["clutter_kind"], item["kind"]),
                             ("clutter_subkind", inst["subkind"], item["subkind"]),
                             ("clutter_storey", inst["storey"], item["storey"]),
                             ("clutter_group", inst["group"], item["id"]),
                             ("clutter_storey_state", inst["storey_state"], jsnum.at(eff.state, item["storey"])),
                             ("clutter_plan", inst["plan"], [o["cx"], o["cy"]])):
        if value != port:
            out[key] += 1
    rec = inst["obb"]
    if not (isinstance(rec, dict) and rec.get("cx") == o["cx"] and rec.get("cy") == o["cy"]
            and all(_number(rec.get(k)) and abs(rec[k] - o[k]) <= OBB_TOLERANCE for k in ("ux", "uy", "a", "b"))):
        out["clutter_obb"] += 1


def _near(plan, prop) -> bool:
    """Whether plan, a record's [x, y], lies within PLAN_TOLERANCE m of the prop's (x, y): the check's own tolerance
    on the plan distance, not a computation of the page."""
    if not (isinstance(plan, (list, tuple)) and len(plan) == 2 and all(_number(v) for v in plan)):
        return False
    return math.hypot(plan[0] - prop.x, plan[1] - prop.y) <= PLAN_TOLERANCE


def _whole(x) -> bool:
    """x is a whole number of JSON, an int that is not a bool."""
    return isinstance(x, numbers.Integral) and not isinstance(x, bool)


def _number(x) -> bool:
    """x is a number of JSON, an int or a float that is not a bool."""
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def main(argv: list[str] | None = None) -> None:
    """Check every finished frame of --dataset against the port on the base scene, write the record as
    paths.milestone_out()/<name>/state_check.json (OUT_DIR/m3/...), append a line to LOG.md with paths.log_line and
    print the summary line. A state_check.json with the same content is left as it is (the summary is printed, nothing
    is logged); one with other content stops the run with the rename instruction for that file. A config.json without
    its combination rule (combination_spec) stops the run before any frame is read, and nothing is written before
    every frame is checked: a frame that cannot be checked stops the run with a ValueError naming its meta.json, and a
    dataset without a frame stops it as well."""
    ap = argparse.ArgumentParser(description="Check the construction states, props and site content of every frame "
                                             "record of a base dataset against the Python port and write "
                                             "work/out/isaac/m3/<dataset>/state_check.json.")
    ap.add_argument("--dataset", required=True, type=lambda text: paths.folder_name(text, "dataset"),
                    help="a dataset folder in work/out/cmp728/sim3d/datasets, e.g. gercekci-v2")
    name = ap.parse_args(argv).dataset
    folder = os.path.join(paths.DATASETS_DIR, name)
    config = frame_ref.confirm_base_dataset(folder)     # before any frame is read
    combination_spec(config)
    pkg = scene_pkg.load_scene(os.path.join(paths.SCENES_DIR, paths.SCENE_ID))
    frames, instances, mismatches, layouts = 0, collections.Counter(), collections.Counter(), {}
    for _, _, frame_dir, meta in frame_ref.iter_frames(folder):
        try:
            mismatches.update(check_frame(pkg, meta, layouts))
            instances.update(inst["kind"] for inst in meta["instances"])
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"{os.path.join(frame_dir, 'meta.json')}: a frame record that cannot be checked "
                             f"({e!r})") from e
        frames += 1
    if not frames:
        raise SystemExit(f"{name}: no frame; nothing written")
    config_sha = frame_ref._config_sha(folder)
    equal = combinations_equal(config)
    content = {"dataset": name, "scene": paths.SCENE_ID, "config_sha256": config_sha, "combinations_equal": equal,
               "frames": frames, "instances": {kind: instances[kind] for kind in KINDS},
               "mismatches": {key: mismatches[key] for key in MISMATCHES}, "code": paths.code_hashes(*CODE_FILES),
               "versions": {"python": platform.python_version(), "numpy": np.__version__}}
    checked, found = sum(content["instances"].values()), sum(content["mismatches"].values())
    out_path = os.path.join(paths.milestone_out(), name, "state_check.json")
    frame_ref._write_list(
        out_path, content, f"{name}: {frames} frames, {checked} instances checked, {found} mismatches",
        paths.rename_text(paths.shown(out_path)),
        f"The state check (state_check.py) compared the storey records of the {frames} frame records of {name} and "
        f"their {checked} instance records ({instances['element']} element, {instances['prop']} prop and "
        f"{instances['clutter']} site content records) with the Python port of the states, props and site content "
        f"and found {found} mismatches. The port's list of combinations {'matched' if equal else 'did not match'} "
        f"config.json's list, order included. It wrote {paths.shown(out_path)} (config.json sha256 "
        f"{config_sha[:16]}).", what="record")


if __name__ == "__main__":
    main()
