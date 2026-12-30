"""The overlay layers of a samedata plan's draws (M5 Task 20; the single and nosite layers since M5 Task 25): the layers
that render_list.py opens over M5's built stages, each with its writer's record.

    PYTHONIOENCODING=utf-8 python -I -B -c "import sys; sys.path.insert(0, '<project>/scripts/isaac'); import m5_layers;
        raise SystemExit(m5_layers.main(['--plan', 'proto1213', '--adds', '<character>=<parts>', ...]))"

    options: --plan NAME (required), --sets S [S ...] (m5_paths.SETS, varied single even, by default; plain, a record,
    only when named), --draws K [K ...] (every draw of the plan by default), --adds NAME=PARTS [...] (the gear that the
    people layer adds to each character, people_var's adds: PARTS the parts of people_var.GEAR_PARTS joined by commas,
    empty for a model that wears both)

A draw's layers (write_draw) lie at render_list.layer_paths(draw), each a new .usda without sublayers, with the record
that its writer returns beside it as <name>.json (render_list.layer_record), written new as m5_paths.record_bytes gives
it, after its layer; all layers of a draw are written in one call. The draw gets the layers of layer_names(sets): the
shared material, people and nosite layers whatever the sets (the label passes flat and tie open the people layer, the
no-site passes of design 5.12 the nosite layer), the sky layer for the varied set, the single layer for the single set,
the even layer for the even set and the plain layer for the plain set (a record since 13 Dec 2026, which no default
names):
- plain: plain_site.write_layer of the build;
- nosite: nosite.write_layer of the build, which hides the browser's kind scopes (nosite.scopes of site.json) over the
  inset and the flat stage alike;
- people: people_var.write_layer of people_var.fit_item for each worker of the draw, in id order: the site items of
  site.json whose class is worker (class 12) and whose kind is not one of M3's added kinds (site_extra.ADDED_KINDS),
  each fitted with its item and side of the draw's page layout, which clutter.page_layout gives under
  draw_usd._effective of the plan draw (m5_stages builds the site layer from that layout, and people_var.fit_rate
  takes it so);
- material: mat_var.write_layer of mat_var.choose(the plan draw's seeds, the texture sets); its record also holds
  mat_var.expect(build, choices) as "expect", whose bindings render_list's read-back takes;
- sky: sky_var.write_layer of sky_var.draw_variety(the plan draw's scene seed, draw_sun(build), the prepared skies),
  which writes the rolled texture sky.hdr beside the layer;
- single: single_light.write_layer of single_light.variety(), the single set's fixed sky and sun (the same for every
  draw; its writer refuses another), which writes the sky rolled to the fixed sun, single.hdr, beside the layer;
- even: even_light.write_layer reading white_path(), the one white.hdr of m5_folder("layers", "even"), which the first
  draw that needs it writes (even_light.white_hdr) and every other draw checks by even_light's rule (_white_texture,
  the check that even_light.write_layer makes of its texture).
They are written in that order (WRITE_ORDER), the writers that check the most against the build first. Each writer
seeds its own draws from the plan draw's seeds (sky_var.draw_variety, mat_var.choose, people_var.model_order), and the
single light draws nothing, so the same draw and assets give the same layers.

draw_sun(built) is the sun of the build's inset stage: the sun_elevation and sun_azimuth of the scene_draw that the
inset manifest records, from which draw_usd authored the stage's DistantLight (look.author_lights: xformOp:rotateXYZ
look.sun_rotate_xyz(el, az), that is (90 - el, 0, az)), once the plan draw names the same sun and the stage file's own
light holds that rotation in float32.

Checks. Before anything of a draw is written: every file that it would write (outputs: the layers, the sky's and the
single layer's textures and the records) must be missing (FileExistsError with paths.rename_text: outputs are never
overwritten), an existing white.hdr must be the white dome (ValueError), and the build (m5_stages.load_built, which
refuses a build that is not the plan draw's), the sun, the sky variety, the single light (single_light.variety), the
no-site scopes (nosite.scopes of site.json), the choices with their expectations and the fits are made. A refusal of a
writer itself after the draw's first file leaves the files written so far in place, since nothing is deleted, and a
new run refuses them with the rename instruction. write_plan checks the files of every draw, an existing white.hdr,
every build, the assets, the single light and the asset list before the first draw is written, writes the draws in the
plan's order and then its run record (also when an error stops it at a draw, with "stop" naming the draw and the
error, which is then raised again), RUN_FORMAT, to m5_folder("records", RECORDS)/<plan>_<YYYYmmdd-HHMMSS>.json, and
appends one LOG.md line through paths.log_line.

The assets (load_assets), {"skies", "textures", "people"} as m5_assets.ASSET_KINDS name them: the prepared skies of
the download record (m5_folder("records")/downloads.json, its items of kind "skies"; sky_var.load_record), every
texture set taken in (mat_var.load_sets) and each character of the download record (the folder of each of its USD
layers of kind "people", m5_folder("assets", "people", name)) taken in by people_var.intake with the gear that the
statement adds names for it; a statement must name every character once. Taking the characters in and fitting them
(people_var's skinning in memory) and reading the single set's prepared sky (single_light.variety and write_layer,
through sky_var.load_record) read downloaded files and their records, so the run is started with python -I and
scripts/isaac on sys.path, as above. The run record names the asset list (m5_assets.asset_list) with its sha256 when
one is written.

Reads pass paths.check_allowed and writes paths.check_writable (the writers', paths.make_folder and paths.write_new);
nothing is deleted and no stage or layer is saved. The module runs in the project environment (usd-core).

Interface:
    layer_names(sets) -> tuple; white_path() -> str; texture_path(layer) -> str; single_texture_path(layer) -> str;
    outputs(draw, names) -> list[str]; draw_sun(built) -> dict;
    workers_of(built) -> list[int]; fits_of(pkg, built, characters) -> list[dict]; load_assets(adds) -> dict;
    adds_statement(items) -> dict | None; write_draw(plan_name, draw_key, sets, *, assets=None, adds=None) -> dict;
    write_plan(plan_name, sets=m5_paths.SETS, *, draws=None, assets=None, adds=None) -> dict;
    parse_args(argv) -> argparse.Namespace; main(argv) -> int.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import math
import os
import platform
import sys
import time

import numpy as np
from pxr import Sdf

import clutter
import draw_usd
import even_light
import look
import m5_assets
import m5_paths
import m5_stages
import mat_var
import nosite
import paths
import people_var
import plain_site
import render_frames
import render_list
import scene_pkg
import single_light
import site_extra
import sky_var

# m5_layers.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("m5_layers.py", "camera.py", "clutter.py", "draw_usd.py", "even_light.py", "figures.py", "frame_ref.py",
              "inset.py", "isaac_app.py", "jsnum.py", "labels.py", "look.py", "m4_paths.py", "m5_assets.py",
              "m5_paths.py", "m5_stages.py", "mat_var.py", "meshes.py", "nosite.py", "parts.py", "paths.py", "pbr.py",
              "people_var.py", "plain_site.py", "render_frames.py", "render_list.py", "scene_pkg.py", "scene_usd.py",
              "shapes.py", "single_light.py", "site_extra.py", "site_models.py", "site_usd.py", "sky_var.py",
              "states.py", "traj_read.py")
SHARED = ("material", "people", "nosite")      # the layers of every draw, whatever the sets
SET_LAYER = {"varied": "sky", "single": "single", "even": "even", "plain": "plain"}    # each render set's own layer
WRITE_ORDER = ("plain", "nosite", "people", "material", "sky", "single", "even")   # those that check the most first
WHITE_NAME = "white.hdr"                       # the even set's dome texture in m5_folder("layers", "even")
DOWNLOADS = "downloads.json"                   # the download record in m5_folder("records")
RECORDS = "layers"                             # m5_folder("records", RECORDS): the run records
RUN_FORMAT = "m5-layers-run/1"
LAYER_SUFFIX, TEXTURE_SUFFIX = ".usda", ".hdr"
ASSETS = {"skies": list, "textures": dict, "people": list}          # the assets' kinds and their containers


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _versions() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__,
            "usd-core": importlib.metadata.version("usd-core")}


# ------------------------------------------------------------------------------------------------ names and places

def layer_names(sets) -> tuple:
    """The overlay layers that a draw needs for the render sets sets, in render_list.LAYERS' order: the shared
    material, people and nosite layers (SHARED) and each set's own (SET_LAYER). ValueError for sets that
    render_list.check_sets refuses (one or more of render_list.RENDER_SETS, each once, as a tuple or a list)."""
    sets = render_list.check_sets(sets)
    wanted = set(SHARED) | {SET_LAYER[name] for name in sets}
    return tuple(name for name in render_list.LAYERS if name in wanted)


def white_path() -> str:
    """The even set's one dome texture, m5_folder("layers", "even")/white.hdr (absolute, forward slashes)."""
    return paths.posix(os.path.join(m5_paths.m5_folder("layers", render_list.LAYERS["even"][0]), WHITE_NAME))


def texture_path(layer: str) -> str:
    """The rolled sky texture that sky_var.write_layer writes beside the sky layer layer: its .usda as .hdr."""
    return layer[:-len(LAYER_SUFFIX)] + TEXTURE_SUFFIX


def single_texture_path(layer: str) -> str:
    """The rolled sky texture that single_light.write_layer writes beside the single layer layer: TEXTURE_NAME
    (single.hdr) in its folder (absolute, forward slashes)."""
    return paths.posix(os.path.join(os.path.dirname(layer), single_light.TEXTURE_NAME))


def outputs(draw: str, names) -> list[str]:
    """Every file that write_draw writes for the layers names of draw (absolute, forward slashes): per layer its file,
    the sky and single layers' textures and its record. white.hdr, which the draws share, is not among them."""
    layers = render_list.layer_paths(draw)
    found = []
    for name in names:
        found.append(layers[name])
        if name == "sky":
            found.append(texture_path(layers[name]))
        elif name == "single":
            found.append(single_texture_path(layers[name]))
        found.append(render_list.layer_record(layers[name]))
    return found


def check_outputs(draw: str, names) -> None:
    """FileExistsError with the rename instruction of the first file of outputs(draw, names) that exists, naming the
    others that exist too; outputs are never overwritten."""
    found = [path for path in outputs(draw, names) if os.path.lexists(paths.check_writable(path))]
    if found:
        others = f"; {paths.joined(found[1:])} exist too" if found[1:] else ""
        raise FileExistsError(f"draw {draw}: {found[0]} exists; {paths.rename_text(found[0])}{others}")


def _white(path: str) -> str:
    """The sha256 of the white.hdr at path once even_light's rule finds it the white dome (even_light._white_texture,
    the check that even_light.write_layer makes of its texture); ValueError naming it otherwise."""
    return even_light._white_texture(path)[1]


# ------------------------------------------------------------------------------------------------ the draw's inputs

def draw_sun(built: dict) -> dict:
    """{"elevation", "azimuth"} (degrees): the sun of the build's inset stage (module docstring), to which the varied
    sky is rolled. ValueError naming the draw when the inset manifest's scene_draw names no finite sun_elevation and
    sun_azimuth, when the plan draw's scene_draw names another sun, and when the light at look.SUN_PATH in the stage
    file (its root layer, read with Sdf through paths.check_allowed; the stage is not composed) does not hold
    look.sun_rotate_xyz of that sun as its xformOp:rotateXYZ in float32."""
    key = built["draw"]
    scene_draw = built["inset"]["content"].get("scene_draw")
    sun = tuple(scene_draw.get(name) if isinstance(scene_draw, dict) else None for name in render_frames.SUN_FIELDS)
    if not all(_number(value) for value in sun):
        raise ValueError(f"draw {key}: the inset manifest's scene_draw names no sun elevation and azimuth as finite "
                         f"numbers ({sun!r})")
    planned = tuple(built["plan_draw"]["scene_draw"].get(name) for name in render_frames.SUN_FIELDS)
    if planned != sun:
        raise ValueError(f"draw {key}: the inset manifest's sun {sun} is not the plan draw's {planned}")
    stage = built["inset"]["usd"]
    layer = Sdf.Layer.FindOrOpen(paths.check_allowed(stage))
    spec = layer.GetAttributeAtPath(Sdf.Path(look.SUN_PATH).AppendProperty("xformOp:rotateXYZ")) if layer else None
    found = [float(v) for v in spec.default] if spec and spec.default is not None else None
    wanted = look.sun_rotate_xyz(*sun)
    if found is None or len(found) != 3 or any(np.float32(f) != np.float32(w) for f, w in zip(found, wanted)):
        raise ValueError(f"draw {key}: the stage {stage} holds the xformOp:rotateXYZ {found} at {look.SUN_PATH}, not "
                         f"{list(wanted)} of the sun at elevation {sun[0]} and azimuth {sun[1]}")
    return {"elevation": float(sun[0]), "azimuth": float(sun[1])}


def workers_of(built: dict) -> list[int]:
    """The ids of the draw's workers, sorted: the items of the build's site.json whose class is worker (class 12) and
    whose kind is not one of M3's added kinds (site_extra.ADDED_KINDS), which are never drawn."""
    return sorted(it["id"] for it in built["site"]["content"]["items"]
                  if it.get("cls") == people_var.WORKER_CLASS and it.get("kind") not in site_extra.ADDED_KINDS)


def fits_of(pkg, built: dict, characters) -> list[dict]:
    """people_var.fit_item of each worker of the draw (workers_of), in id order, with its item and side of the draw's
    page layout (clutter.page_layout of the scene package pkg under draw_usd._effective of the plan draw's record) and
    the plan draw's seeds. ValueError naming the draw when the layout's workers are not site.json's, and fit_item's."""
    key, plan_draw = built["draw"], built["plan_draw"]
    record = m5_stages.draw_record(built["dataset"], plan_draw)
    page = clutter.page_layout(pkg, draw_usd._effective(pkg, record), plan_draw["scene_draw"])
    layout = {it["id"]: it for it in page.layout.items if it.get("kind") == people_var.WORKER_KIND}
    wanted = workers_of(built)
    if sorted(layout) != wanted:
        raise ValueError(f"draw {key}: the page layout's workers {sorted(layout)} are not site.json's {wanted}")
    seeds = plan_draw["scene_draw"]["seeds"]
    return [people_var.fit_item(layout[i], page.layout.side[i], seeds, characters) for i in wanted]


# ------------------------------------------------------------------------------------------------ the assets

def _check_assets(assets) -> dict:
    """assets once it holds the kinds of ASSETS, each in its container; ValueError naming the others."""
    given = assets if isinstance(assets, dict) else {}
    wrong = [kind for kind, kinds in ASSETS.items() if not isinstance(given.get(kind), kinds)]
    if wrong:
        raise ValueError(f"the assets hold {paths.joined(list(ASSETS))} (a list of sky records, texture sets by family "
                         f"and a list of character records); {paths.joined(wrong)} missing or of another type")
    return assets


def _download_items() -> tuple[list, str]:
    """(the items of the download record m5_folder("records")/downloads.json, its path); ValueError for a file that
    holds no list of items."""
    path = paths.posix(os.path.join(m5_paths.m5_folder("records"), DOWNLOADS))
    record = paths.read_json(path)
    items = record.get("items") if isinstance(record, dict) else None
    if not (isinstance(items, list) and all(isinstance(item, dict) for item in items)):
        raise ValueError(f"{path} is not the download record: it holds no list of items")
    return items, path


def _sky_names(items: list, where: str) -> list[str]:
    """The names of the download record's skies in its order; ValueError for a name given twice."""
    names = [item.get("name") for item in items if item.get("kind") == "skies"]
    twice = sorted({str(name) for name in names if names.count(name) > 1})
    if twice:
        raise ValueError(f"{where} names the skies {paths.joined(twice)} twice")
    return names


def _characters(items: list, where: str) -> dict:
    """{name: folder} of the download record's characters: the folder of each USD layer of kind "people"
    (m5_assets.LAYER_SUFFIXES), named after it, which must be m5_folder("assets", "people", name). ValueError for a
    layer elsewhere, two layers of one character and no character."""
    found = {}
    for item in items:
        path = item.get("path")
        if item.get("kind") != "people" or not isinstance(path, str) or (
                os.path.splitext(path)[1].lower() not in m5_assets.LAYER_SUFFIXES):
            continue
        folder = os.path.dirname(path)
        name = os.path.basename(folder)
        place = m5_paths.m5_folder("assets", "people", name)
        if os.path.normcase(os.path.abspath(folder)) != os.path.normcase(os.path.abspath(place)):
            raise ValueError(f"{where}: the character {path} does not lie in {paths.posix(place)}")
        if name in found:
            raise ValueError(f"{where} names two USD layers of the character {name}")
        found[name] = paths.posix(place)
    if not found:
        raise ValueError(f"{where} names no character (a USD layer of kind people)")
    return found


def load_assets(adds) -> dict:
    """{"skies", "textures", "people"} (module docstring): the download record's skies by sky_var.load_record, every
    texture set by mat_var.load_sets and each of its characters by people_var.intake with adds[name], the parts of
    people_var.GEAR_PARTS that the people layer adds to it. ValueError, before any asset is read, for adds that is not
    a dict naming every character of the download record once and nothing else; and the readers' refusals."""
    items, where = _download_items()
    folders = _characters(items, where)
    if adds is None:
        raise ValueError(f"the people layer needs the gear that it adds to each character (people_var.intake's adds): "
                         f"--adds NAME=PARTS for {paths.joined(sorted(folders))}, PARTS empty for a model that wears "
                         f"both")
    if not isinstance(adds, dict):
        raise ValueError(f"the gear statement is a dict {{character: parts}}, not a {type(adds).__name__}")
    missing, unknown = sorted(set(folders) - set(adds)), sorted(set(adds) - set(folders))
    if missing or unknown:
        raise ValueError(f"the gear statement must name each character of {where} once: "
                         f"{paths.joined(missing) if missing else 'none'} not stated, "
                         f"{paths.joined(unknown) if unknown else 'none'} not among its characters")
    skies = [sky_var.load_record(name) for name in _sky_names(items, where)]
    return {"skies": skies, "textures": mat_var.load_sets(),
            "people": [people_var.intake(folders[name], name, adds=adds[name]) for name in sorted(folders)]}


def adds_statement(items) -> dict | None:
    """{character: [parts]} of --adds' (name, parts) pairs; None when none is given. ValueError for a character named
    twice."""
    if items is None:
        return None
    found = {}
    for name, parts in items:
        if name in found:
            raise ValueError(f"--adds names the character {name} twice")
        found[name] = list(parts)
    return found


def _asset_summary(assets: dict) -> dict:
    """The assets as the run record names them: each sky's name, kind and image, each texture set's name and maps'
    sha256 by family, and each character's name, layer, its sha256 and its adds."""
    textures = {}
    for family, records in assets["textures"].items():
        records = list(records.values()) if isinstance(records, dict) else list(records)
        textures[family] = [{"name": r["name"], "maps": {kind: r["maps"][kind]["sha256"] for kind in mat_var.MAP_NAMES}}
                            for r in records]
    return {"skies": [{"name": r.get("name"), "kind": r.get("kind"),
                       "image": {key: (r.get("image") or {}).get(key) for key in ("path", "sha256")}}
                      for r in assets["skies"]],
            "textures": textures,
            "people": [{"name": c["name"], "usd": c["usd"], "sha256": c["files"][c["usd"]]["sha256"],
                        "adds": c.get("adds")} for c in assets["people"]]}


def _asset_list() -> dict | None:
    """{"path", "sha256"} of M5's asset list once m5_assets.asset_list reads it as one; None when none is written."""
    path = m5_assets.asset_list_path()
    if not os.path.isfile(paths.check_allowed(path)):
        return None
    m5_assets.asset_list()
    return {"path": paths.posix(path), "sha256": paths.sha256(paths.read_bytes(path))}


# ------------------------------------------------------------------------------------------------ writing

def _write(pkg, built: dict, sets: tuple, assets: dict, began: float, single: dict | None = None) -> dict:
    """Write the layers of layer_names(sets) of the build built with their records (module docstring), all of them in
    this one call, and return the draw's summary: {"draw", "sets", "sun", "layers" ({name: {"path", "sha256", "bytes",
    "record", "record_sha256"}}), "texture", "white", "sky", "single", "material", "people", "nosite", "plain",
    "seconds"}. single is single_light.variety()'s fixed light, taken anew when None and the single layer is wanted."""
    key = built["draw"]
    names = layer_names(sets)
    layers = render_list.layer_paths(key)
    check_outputs(key, names)
    white, white_sha256, white_found = (white_path(), None, False) if "even" in names else (None, None, False)
    if white is not None and os.path.lexists(paths.check_writable(white)):
        white_sha256, white_found = _white(white), True
    sun = draw_sun(built)
    seeds = built["plan_draw"]["scene_draw"]["seeds"]
    variety = (sky_var.draw_variety(seeds["geometry"], sun["elevation"], sun["azimuth"], assets["skies"])
               if "sky" in names else None)
    if "single" in names and single is None:
        single = single_light.variety()        # the fixed light, the same for every draw; its writer checks it again
    if "nosite" in names:
        try:
            nosite.scopes(built["site"]["content"])     # the kind scopes it will hide; its writer checks the stages
        except ValueError as error:
            raise ValueError(f"draw {key}: {error}") from None
    choices = mat_var.choose(seeds, assets["textures"])
    expect = mat_var.expect(built, choices)
    fits = fits_of(pkg, built, assets["people"])
    records, written = {}, {}
    for name in (name for name in WRITE_ORDER if name in names):
        layer = layers[name]
        if name == "plain":
            record = plain_site.write_layer(layer, built)
        elif name == "nosite":
            record = nosite.write_layer(layer, built)
        elif name == "people":
            record = people_var.write_layer(layer, built, fits)
        elif name == "material":
            record = {**mat_var.write_layer(layer, built, choices), "expect": expect}
        elif name == "sky":
            record = sky_var.write_layer(layer, variety)
        elif name == "single":
            record = single_light.write_layer(layer, single)
        else:                                  # the even layer
            if not white_found:
                white_bytes = even_light.white_hdr()
                paths.make_folder(os.path.dirname(white))
                paths.write_new(white, white_bytes)
                white_sha256 = paths.sha256(white_bytes)
            record = even_light.write_layer(layer, white)
        raw = m5_paths.record_bytes(record)
        paths.write_new(render_list.layer_record(layer), raw)
        data = paths.read_bytes(layer)
        records[name] = record
        written[name] = {"path": layer, "sha256": paths.sha256(data), "bytes": len(data),
                         "record": render_list.layer_record(layer), "record_sha256": paths.sha256(raw)}
    people = records["people"]
    sky = records.get("sky")
    fixed = records.get("single")
    hidden = records.get("nosite")
    plain = records.get("plain")
    return {"draw": key, "sets": list(sets), "sun": sun, "layers": {name: written[name] for name in names},
            "texture": None if sky is None else {f: sky["texture"][f] for f in ("path", "sha256", "roll")},
            "white": None if white is None else {"path": white, "sha256": white_sha256, "written": not white_found},
            "sky": None if variety is None else {f: variety[f] for f in (
                "sky", "weather", "sky_kind", "roll", "elevation_gap", "within_tolerance", "sky_factor", "sun_factor",
                "radiance_scale")},
            "single": None if fixed is None else {
                "sky": fixed["variety"]["sky"],
                "light": {f: fixed["variety"]["draw"][f] for f in ("elevation", "azimuth")},
                "texture": {f: fixed["texture"][f] for f in ("path", "sha256", "roll")}},
            "material": {f: records["material"][f] for f in ("kept", "unused", "bound")},
            "people": {"workers": [fit["item"] for fit in fits],
                       "fitted": [entry["item"] for entry in people["people"]],
                       "kept": people["kept"], "meshes": people["counts"]["meshes"],
                       "fits": [{f: fit[f] for f in ("item", "pose", "model", "fallback", "scale", "shrink",
                                                     "excess_m")} for fit in fits]},
            "nosite": None if hidden is None else {
                "hidden": hidden["hidden"], "kinds": hidden["kinds"], "items": hidden["counts"]["items"],
                "meshes": hidden["counts"]["meshes"]},
            "plain": None if plain is None else {f: plain["counts"][f] for f in ("items", "meshes", "triangles")},
            "seconds": round(time.perf_counter() - began, 3)}


def _plan_draws(plan: dict, plan_name: str, draws) -> list[dict]:
    """The plan's draw records of the keys draws, in the plan's order (all of them for None); ValueError naming the
    keys that the plan lacks, or for none named."""
    keys = [d["key"] for d in plan["draws"]]
    wanted = keys if draws is None else list(dict.fromkeys(draws))
    unknown = [key for key in wanted if key not in keys]
    if unknown or not wanted:
        raise ValueError(f"plan {plan_name} has no draw {paths.joined(unknown) if unknown else '(none named)'}")
    return [d for d in plan["draws"] if d["key"] in wanted]


def _scene():
    return scene_pkg.load_scene(os.path.join(paths.SCENES_DIR, paths.SCENE_ID))


def write_draw(plan_name: str, draw_key: str, sets, *, assets=None, adds=None) -> dict:
    """Write the overlay layers of layer_names(sets) of the draw draw_key of the plan plan_name with their records, at
    render_list.layer_paths(draw_key), all in this one call, and return the draw's summary with the plan's name, sha256
    and dataset (module docstring). assets as load_assets gives them (load_assets(adds) when None). Every check of the
    module docstring comes before anything of the draw is written: ValueError for sets that render_list.check_sets
    refuses, a draw that the plan lacks and assets without their kinds, FileExistsError with the rename instruction for
    a file that exists, and the refusals of the build, draw_sun, the choosers, the single light, the no-site scopes and
    the fits."""
    began = time.perf_counter()
    sets = render_list.check_sets(sets)
    names = layer_names(sets)
    plan, plan_sha256 = m5_stages.read_plan(plan_name)
    (plan_draw,) = _plan_draws(plan, plan_name, [draw_key])
    check_outputs(draw_key, names)
    if assets is not None:
        _check_assets(assets)
    built = m5_stages.load_built(plan["dataset"], plan_draw)
    assets = _check_assets(load_assets(adds) if assets is None else assets)
    one = _write(_scene(), built, sets, assets, began)
    return {"plan": plan_name, "plan_sha256": plan_sha256, "dataset": plan["dataset"], **one}


def _record_path(folder: str, stem: str) -> str:
    """folder/<stem>.json, or folder/<stem>-<n>.json with the first n from 1 whose file does not exist yet."""
    path, n = os.path.join(folder, f"{stem}.json"), 0
    while os.path.lexists(paths.check_writable(path)):
        n += 1
        path = os.path.join(folder, f"{stem}-{n}.json")
    return path


def _draw_line(one: dict) -> str:
    sky, single, hidden = one["sky"], one["single"], one["nosite"]
    sky_text = "" if sky is None else f"; sky {sky['sky']} ({sky['weather']}, rolled {sky['roll']} columns)"
    sky_text += "" if single is None else f"; single sky rolled {single['texture']['roll']} columns"
    sky_text += "" if hidden is None else f"; {len(hidden['hidden'])} site scopes hidden"
    people = one["people"]
    return (f"{one['draw']}: {', '.join(one['layers'])} written in {one['seconds']:.1f} s{sky_text}; "
            f"{len(people['fitted'])} of {len(people['workers'])} workers posed")


def _finish(record: dict) -> dict:
    """Write the run record new into m5_folder("records", RECORDS), append its LOG.md line and return it with its
    path."""
    folder = m5_paths.m5_folder("records", RECORDS)
    paths.make_folder(folder)
    path = _record_path(folder, f"{record['plan']}_{time.strftime('%Y%m%d-%H%M%S')}")
    paths.write_new(path, m5_paths.record_bytes(record))
    counts, stop = record["counts"], record["stop"]
    weather = paths.joined([f"{n} {name}" for name, n in counts["weather"].items()]) if counts["weather"] else "none"
    stop_text = f" The run stopped at draw {stop['draw']}: {' '.join(stop['error'].split())}." if stop else ""
    paths.log_line(f"The M5 overlay layers (m5_layers.py, Task 20) of plan {record['plan']} (sha256 "
                   f"{record['plan_sha256'][:16]}) for the sets {paths.joined(record['sets'])} were written for "
                   f"{counts['draws']} of its {len(record['selected'])} selected draws into "
                   f"{paths.posix(m5_paths.m5_folder('layers'))}: {counts['layers']} layers ("
                   f"{paths.joined(record['layers'])}) with their records, {counts['bytes'] / 1e6:.1f} MB; "
                   f"{counts['fitted']} of {counts['workers']} workers posed, {counts['kept']} kept M3's figure; "
                   f"varied skies {weather}.{stop_text} Run record {paths.shown(path)}.")
    return {"path": paths.posix(path), **record}


def write_plan(plan_name: str, sets=m5_paths.SETS, *, draws=None, assets=None, adds=None) -> dict:
    """Write the overlay layers of layer_names(sets) of every draw of the plan plan_name (or of the keys draws) with
    their records, then the run record and its LOG.md line (module docstring), and return the run record with its
    "path". The files of every draw, an existing white.hdr, every build, the assets, the single light
    (single_light.variety, taken once for every draw) and the asset list are checked before the first draw is written
    (write_draw's refusals); an error while a draw is written stops the run once the run record is written with the
    stop, and is raised again."""
    began = time.perf_counter()
    sets = render_list.check_sets(sets)
    names = layer_names(sets)
    plan, plan_sha256 = m5_stages.read_plan(plan_name)
    selected = _plan_draws(plan, plan_name, draws)
    for plan_draw in selected:
        check_outputs(plan_draw["key"], names)
    if "even" in names and os.path.lexists(paths.check_writable(white_path())):
        _white(white_path())
    if assets is not None:
        _check_assets(assets)
    builts = [m5_stages.load_built(plan["dataset"], plan_draw) for plan_draw in selected]
    paths.check_writable(m5_paths.m5_folder("records", RECORDS))
    assets = _check_assets(load_assets(adds) if assets is None else assets)
    single = single_light.variety() if "single" in names else None    # the fixed light, the same for every draw
    head = {"format": RUN_FORMAT, "plan": plan_name, "plan_sha256": plan_sha256, "dataset": plan["dataset"],
            "sets": list(sets), "layers": list(names), "selected": [d["key"] for d in selected],
            "assets": _asset_summary(assets), "asset_list": _asset_list(), "code": paths.code_hashes(*CODE_FILES),
            "versions": _versions()}
    pkg = _scene()
    done = []
    for built in builts:
        try:
            done.append(_write(pkg, built, sets, assets, time.perf_counter(), single))
        except Exception as error:             # recorded in the run record, then raised again
            _finish(_run(head, done, {"draw": built["draw"], "error": f"{type(error).__name__}: {error}"}, began))
            raise
        print(_draw_line(done[-1]), flush=True)
    return _finish(_run(head, done, None, began))


def _run(head: dict, done: list, stop, began: float) -> dict:
    """The run record: head (the plan, the sets and layers, the draws selected, the assets, the asset list, the code
    hashes and the versions), the draws written (write_draw's summaries without the plan), the stop or None, the
    counts and the seconds."""
    weather = {}
    for one in done:
        if one["sky"] is not None:
            weather[one["sky"]["weather"]] = weather.get(one["sky"]["weather"], 0) + 1
    counts = {"draws": len(done), "layers": sum(len(one["layers"]) for one in done),
              "bytes": sum(entry["bytes"] for one in done for entry in one["layers"].values()),
              "workers": sum(len(one["people"]["workers"]) for one in done),
              "fitted": sum(len(one["people"]["fitted"]) for one in done),
              "kept": sum(len(one["people"]["kept"]) for one in done), "weather": dict(sorted(weather.items()))}
    return {**head, "draws": done, "stop": stop, "counts": counts, "seconds": round(time.perf_counter() - began, 3)}


# ------------------------------------------------------------------------------------------------ the command line

def _name(text: str) -> str:
    """--plan and --draws: a name that m5_paths.check_name accepts (argparse.ArgumentTypeError otherwise)."""
    try:
        return m5_paths.check_name(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _adds_item(text: str) -> tuple:
    """--adds NAME=PARTS: (the character's name, a plain name, [its parts]), PARTS the parts of people_var.GEAR_PARTS
    joined by commas, each once, or empty (argparse.ArgumentTypeError otherwise)."""
    name, sep, given = text.partition("=")
    parts = given.split(",") if given else []
    try:
        if not sep:
            raise ValueError(f"{text!r} is not NAME=PARTS")
        m5_paths.check_name(name)
        if any(part not in people_var.GEAR_PARTS for part in parts) or len(set(parts)) != len(parts):
            raise ValueError(f"{text!r}: PARTS are parts of {paths.joined(list(people_var.GEAR_PARTS))}, each once, "
                             "joined by commas, or none")
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    return name, parts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """--plan NAME (required), --sets S [S ...] (of render_list.RENDER_SETS; m5_paths.SETS by default), --draws K
    [K ...] (every draw of the plan by default) and --adds NAME=PARTS [...] (the gear statement, adds_statement's
    items)."""
    ap = argparse.ArgumentParser(description="Write the overlay layers of the draws of a samedata plan (sky, single, "
                                             "even, material, people, nosite and plain, as the render sets need them) "
                                             "with their records into D:/isaac/out/m5/layers (m5_layers.py, M5 Tasks 20 "
                                             "and 25).")
    ap.add_argument("--plan", required=True, type=_name, help="a plan of work/out/samedata/plans, e.g. proto1213")
    ap.add_argument("--sets", nargs="+", default=list(m5_paths.SETS), choices=list(render_list.RENDER_SETS),
                    help="the render sets whose layers the draws get (m5_paths.SETS by default: varied single even; "
                         "plain, a record, only when named); the material, people and nosite layers whatever the sets")
    ap.add_argument("--draws", nargs="+", type=_name, help="only these draws of the plan, e.g. c040_d02 c072_d05")
    ap.add_argument("--adds", nargs="+", type=_adds_item, metavar="NAME=PARTS",
                    help="for each character of the download record, the parts of M3's gear that the people layer "
                         "adds to it (helmet, vest, or helmet,vest; empty for a model that wears both)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Write the layers of --plan's draws (or of --draws) for --sets with the assets of load_assets and the gear
    statement of --adds (write_plan), printing a line per draw and the run record's path. Returns 0."""
    args = parse_args(argv)
    run = write_plan(args.plan, tuple(args.sets), draws=args.draws, adds=adds_statement(args.adds))
    counts = run["counts"]
    print(f"{run['plan']}: {counts['layers']} layers of {counts['draws']} draws, {counts['bytes'] / 1e6:.1f} MB in "
          f"{run['seconds']:.1f} s; {counts['fitted']} of {counts['workers']} workers posed; run record "
          f"{paths.shown(run['path'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
