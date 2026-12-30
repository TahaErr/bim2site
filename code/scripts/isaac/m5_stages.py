"""M5's realistic stages for the draws of a samedata plan (M5 Task 5, design 5.2).

build_draw(dataset, plan_draw, out_root=None, *, plan=None) builds one draw of a plan (a samedata-plan/1 draw record,
{"key", "scene_draw", "storeys"}) into the new folder draw_folder(dataset, key, out_root), <root>/<dataset>/<key>/
(m5_paths.draw_folder), whose root is stages_root() (m5_paths.stages_root(): D:/isaac/out/m5/stages) or the out_root
given:
- site/: site_usd.write_site of the draw with SETTINGS, the realistic look, no added kind shown and M3's floor dirt on
  (design 5.2: the five kinds that M3's full variant adds are content that the other two simulators lack; write_site
  still writes their items, into scopes that it hides, and records the added group as off, as in M3's carryover);
- inset/ and flat/: draw_usd.write_draw of the draw in each flavour over that site layer, the root layer selecting the
  look SETTINGS["look"] (stage.usdc, manifest.json and, in the inset flavour, dome.hdr);
- build.json, last: M5's build record (below), so that a folder without it is an unfinished build.
The base scene is M3's, BASE_MANIFEST, which M5 reads and never writes. The record that the M3 writers take is
draw_record's (the dataset, the plan draw's key as the draw, its scene_draw and its storey records), and the effective
states and drawn bodies are those of draw_usd.main (draw_usd._effective and parts.draw_parts). draw_usd.main itself is
not used, since it writes into M3's folders. The flavours must hold the same part prims, hidden bodies and values, as
draw_usd.main checks (its minor 136). build_draw returns {"draw", "folder", "site", "inset", "flat" (the paths of
site.usdc and of each flavour's stage.usdc), "record" (build.json), "manifests" ({"site", "inset", "flat"}: the sha256
of site.json and of each manifest.json), "bytes" (of every file it wrote), "counts" and "seconds"}, paths absolute
with forward slashes.

build.json: {"dataset", "draw", "plan" ({"name", "sha256"} of the plan it was built for, or None), "plan_draw" (the
plan draw's key, scene_draw and storeys), "settings" (site.json's), "base" {"manifest", "manifest_sha256"}, "site",
"inset" and "flat" (each {"manifest", "manifest_sha256", "usd", "usd_sha256", "digest_sha256"}), "counts"
{"part_prims", "by_class", "hidden", "site_items", "site_meshes", "site_triangles", "site_by_kind"}, "bytes" (per
file and "total", build.json left out), "seconds" {"site", "inset", "flat", "total"}, "code" (paths.code_hashes of
CODE_FILES, for the record: the stale rule below checks the code of the stages' writers), "versions"}.

load_built(dataset, plan_draw, out_root=None) reads a build back before a session and returns built: {"dataset",
"draw", "folder", "plan_draw", "scene_id" (the base's), "settings", "build", "base", "site", "inset" and "flat"}, each
of the last five {"path" (the JSON file), "sha256" (of the bytes read), "content"}, and for site, inset and flat also
"usd" (site.usdc or stage.usdc) and "usd_sha256". The second argument is the plan's draw record, not its key alone
(TypeError), since the build must equal its scene_draw and storey records. It raises ValueError naming the draw, and
writes nothing, when (Review Focus 1, checked first) the plan draw's scene_draw or storey records are not those that
build.json records, or when the build is missing, unfinished or stale: a manifest that is missing, not a JSON object or
not the file build.json hashes; a stage manifest that is not of the dataset's draw and flavour or names another stage
file, site layer or base manifest; a stage that render_frames._stale finds stale (its rules, here on M5's folders: the
stage file's sha256, the manifest's code hashes against today's files, its calibration, its scene_draw against the
plan draw's, the base manifest and base USD file, textures.json, the dome texture beside the inset stage, and the site
layer by _site_stale: its files, site.json's code hashes, the look and pbr.json); code hashes that are not exactly
today's draw_usd.CODE_FILES (stage manifests) or site_usd.CODE_FILES (site.json); a stage whose effective states are
not the plan's storey records' state, slab_above and floor; or settings other than SETTINGS. Its first checks (the
draw folder and build.json exist, build.json is a JSON object of the dataset's draw, and Review Focus 1) are
m5_paths.read_build's, which needs no pxr, so that render_list.main makes the same checks before Isaac Sim starts.

path_value(built) is {prim path: value in inst.png} of a build: the base manifest's elements and ground, then the draw
manifest's parts and site meshes, which hold site.json's. ValueError naming the draw when the inset and flat manifests
name other values, when site.json's values are not among the draw manifest's, when the base and the draw manifest name
one path both, or for a value that is not an int from 0 to site_usd.MAX_VALUE.

main(argv) builds the draws of a plan that have no folder yet, keeps those whose build load_built finds fresh, and
refuses (FileExistsError with the rename instruction) any other existing draw folder; every draw is checked before
anything is written. It writes a run record (the plan, each draw built with its seconds, bytes and counts, the draws
kept, the totals, code hashes and versions) to work/out/isaac/m5/records/stages/<plan>_<YYYYmmdd-HHMMSS>.json, appends
a line to LOG.md (paths.log_line), prints a line per draw and returns 0:

    PYTHONIOENCODING=utf-8 python -B scripts/isaac/m5_stages.py --plan proto1213 [--draws c040_d02 c072_d05]

The plan is read through scripts/samedata's plan.read_plan only (design call 7), with scripts/samedata appended to
sys.path at call time; its sha256 is recorded. A stages root given to build_draw, load_built or draw_folder must not
lie in paths.ISX_OUT or paths.OUT_DIR outside their m5 folders (ValueError), so that M5 never writes into M3's or M4's
places. Files are read through paths.check_allowed (paths.read_bytes) and written through paths.check_writable
(paths.write_new); the M3 writers export their layers through scene_usd.export_new. The module runs in the project
environment (usd-core); render_frames and isaac_app, which it imports for render_frames._stale, load Isaac Sim only
inside a session, so nothing of Isaac Sim is loaded here.
"""
from __future__ import annotations

import argparse
import copy
import importlib.metadata
import os
import platform
import re
import sys
import time

import numpy as np

import draw_usd
import m5_paths
import parts
import paths
import render_frames
import scene_pkg
import scene_usd
import site_usd

# M5's site settings (site_usd's form): the realistic look, none of M3's added kinds shown, M3's floor dirt on
SETTINGS = {"look": "realistic", "added": (), "dirt": True}
# M3's base scene manifest, which every M5 stage sublayers (read only)
BASE_MANIFEST = f"{paths.milestone_isx('m3')}/scene/{paths.SCENE_ID}/{scene_usd.MANIFEST_NAME}"
BUILD_NAME = m5_paths.BUILD_NAME               # "build.json": M5's build record, beside the site layer and the stages
SITE_FOLDER = draw_usd.SITE_FOLDER             # "site"
FLAVOURS = draw_usd.FLAVOURS                   # ("inset", "flat")
DRAW_KEYS = m5_paths.DRAW_KEYS                 # a plan draw's fields (samedata plan.DRAW_KEYS)
STOREY_STATES = ("state", "slab_above", "floor")    # the storey fields of a stage manifest's "effective"
SAMEDATA_DIR = os.path.join(paths.PROJECT, "scripts", "samedata")
SHA256 = re.compile(r"[0-9a-f]{64}")
# m5_stages.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("m5_stages.py", "draw_usd.py", "m5_paths.py", "parts.py", "paths.py", "render_frames.py",
              "scene_pkg.py", "scene_usd.py", "site_usd.py", "states.py", "meshes.py", "jsnum.py", "labels.py",
              "inset.py", "look.py", "clutter.py", "figures.py", "pbr.py", "shapes.py", "site_extra.py",
              "site_models.py", "isaac_app.py", "frame_ref.py", "camera.py")


# ------------------------------------------------------------------------------------------------ places and plans

def read_plan(name: str) -> tuple[dict, str]:
    """(the plan name, the sha256 of its file's bytes), read by scripts/samedata's plan.read_plan, the one reader of
    plans (its guard admits only the plans folder; it checks the .sha256 file, the bytes' form and check_plan), with
    scripts/samedata appended to sys.path when absent. ValueError for a name that is not plain."""
    if not paths.is_plain(name):
        raise ValueError(f"{name!r} is not a plain plan name")
    if SAMEDATA_DIR not in sys.path:
        sys.path.append(SAMEDATA_DIR)
    import plan as plan_module                 # scripts/samedata/plan.py, not a scripts/isaac module
    plan = plan_module.read_plan(name)
    return plan, plan_module.sha256(plan_module.plan_bytes(plan))  # read_plan found these bytes equal to the file's


def stages_root() -> str:
    """The root of M5's draw stages, m5_paths.stages_root() (D:/isaac/out/m5/stages, read at call time); _root,
    draw_folder and load_built take it from here when no out_root is given."""
    return m5_paths.stages_root()


def _root(out_root: str | None) -> str:
    """The stages root, absolute: stages_root() for None, else out_root. ValueError for a root in paths.ISX_OUT or
    paths.OUT_DIR outside their m5 folder (m5_paths.check_stages_root: the write guard alone would let M3's and M4's
    places pass)."""
    return m5_paths.check_stages_root(stages_root() if out_root is None else out_root)


def draw_folder(dataset: str, key: str, out_root: str | None = None) -> str:
    """<root>/<dataset>/<key>, the folder of a draw's M5 build: m5_paths.draw_folder with the root stages_root() for
    None, else out_root. ValueError for a dataset or a key that m5_paths.check_name refuses and for a root outside
    M5's places."""
    return m5_paths.draw_folder(dataset, key, stages_root() if out_root is None else out_root)


def _files(folder: str) -> dict:
    """The paths of a draw folder's files: site.usdc and site.json, each flavour's stage, manifest and (inset) dome,
    and build.json."""
    site = os.path.join(folder, SITE_FOLDER)
    found = {"site_usd": os.path.join(site, site_usd.SITE_NAME), "site_json": os.path.join(site, site_usd.SITE_JSON)}
    for flavour in FLAVOURS:
        found[f"{flavour}_usd"] = os.path.join(folder, flavour, draw_usd.STAGE_NAME)
        found[f"{flavour}_manifest"] = os.path.join(folder, flavour, draw_usd.MANIFEST_NAME)
    found["inset_dome"] = os.path.join(folder, "inset", draw_usd.DOME_NAME)
    found["build"] = os.path.join(folder, BUILD_NAME)
    return found


def draw_record(dataset: str, plan_draw: dict) -> dict:
    """The record that site_usd.write_site and draw_usd.write_draw take for a plan draw, the fields of an M2 frame
    record that they read: {"dataset", "draw" (the plan draw's key), "scene_draw", "storeys"} (deep copies). TypeError
    or ValueError from m5_paths.plan_draw_key for a plan draw without a key, scene_draw or storeys."""
    key = m5_paths.plan_draw_key(plan_draw)
    return {"dataset": dataset, "draw": key, "scene_draw": copy.deepcopy(plan_draw["scene_draw"]),
            "storeys": copy.deepcopy(plan_draw["storeys"])}


def _settings() -> dict:
    """SETTINGS as site.json records them (site_usd's form: the added kinds as a list)."""
    return {"look": SETTINGS["look"], "added": list(SETTINGS["added"]), "dirt": SETTINGS["dirt"]}


def _effective_of(storeys: list) -> dict:
    """The "effective" record of a stage manifest that storey records give: {state, slab_above, floor} as lists."""
    return {field: [s.get(field) if isinstance(s, dict) else None for s in storeys] for field in STOREY_STATES}


# ------------------------------------------------------------------------------------------------ building

def build_draw(dataset: str, plan_draw: dict, out_root: str | None = None, *, plan: dict | None = None) -> dict:
    """Build the draw plan_draw of a plan of dataset into the new folder draw_folder(dataset, key, out_root) (module
    docstring); plan, when given, is {"name", "sha256"} of the plan, recorded in build.json. Returns {"draw", "folder",
    "site", "inset", "flat", "record", "manifests", "bytes", "counts", "seconds"}.

    Before anything is written: TypeError or ValueError for a plan draw without a key, scene_draw or storeys,
    ValueError for names that m5_paths.check_name refuses, a stages root outside M5's places or a plan record that is
    not a plain name and a sha256, PermissionError from the guards, FileExistsError with the rename instruction when
    the draw folder exists, and ValueError from draw_usd._effective when the storey records are not the port's states.
    The M3 writers raise their own refusals before they write (site_usd.write_site, draw_usd.write_draw); a ValueError
    after the flavours are written (their prims differ) leaves the folder without build.json."""
    began = time.perf_counter()
    record = draw_record(dataset, plan_draw)
    key = record["draw"]
    folder = draw_folder(dataset, key, out_root)
    files = _files(folder)
    for path in files.values():
        paths.check_allowed(paths.check_writable(path))      # on the strings only: nothing is opened
    if os.path.lexists(folder):
        raise FileExistsError(paths.rename_text(folder))
    if plan is not None and not (isinstance(plan, dict) and set(plan) == {"name", "sha256"}
                                 and paths.is_plain(plan["name"]) and isinstance(plan["sha256"], str)
                                 and SHA256.fullmatch(plan["sha256"])):
        raise ValueError(f"plan record {plan!r}: expected {{'name': a plain name, 'sha256': a hex sha256}}")
    pkg = scene_pkg.load_scene(os.path.join(paths.SCENES_DIR, paths.SCENE_ID))
    eff = draw_usd._effective(pkg, record)   # as draw_usd.main computes them
    drawn = parts.draw_parts(pkg, eff)
    seconds = {}
    step = time.perf_counter()
    site = site_usd.write_site(pkg, eff, drawn, record, os.path.join(folder, SITE_FOLDER), dict(SETTINGS),
                               BASE_MANIFEST)
    seconds["site"] = round(time.perf_counter() - step, 3)
    made = {}
    for flavour in FLAVOURS:
        step = time.perf_counter()
        made[flavour] = draw_usd.write_draw(pkg, BASE_MANIFEST, record, os.path.join(folder, flavour), flavour,
                                            files["site_json"], SETTINGS["look"])
        seconds[flavour] = round(time.perf_counter() - step, 3)
    inset, flat = made["inset"], made["flat"]
    if any(inset[field] != flat[field] for field in ("counts", "hidden", "path_value")):
        raise ValueError(f"draw {key}: its inset and flat stages hold other part prims, hidden bodies or values "
                         f"(draw_usd.main's minor 136); {paths.posix(folder)} is left without {BUILD_NAME}")
    written = {name: os.path.getsize(path) for name, path in files.items() if name != "build"}
    manifests = {"site": paths.sha256(paths.read_bytes(files["site_json"]))}
    entries = {"site": {"manifest": paths.posix(files["site_json"]), "manifest_sha256": manifests["site"],
                        "usd": site["usd"], "usd_sha256": site["usd_sha256"], "digest_sha256": site["digest_sha256"]}}
    for flavour in FLAVOURS:
        manifests[flavour] = paths.sha256(paths.read_bytes(files[f"{flavour}_manifest"]))
        entries[flavour] = {"manifest": paths.posix(files[f"{flavour}_manifest"]),
                            "manifest_sha256": manifests[flavour], "usd": made[flavour]["usd"],
                            "usd_sha256": made[flavour]["usd_sha256"],
                            "digest_sha256": made[flavour]["digest_sha256"]}
    counts = {"part_prims": inset["counts"]["prims"], "by_class": inset["counts"]["by_class"],
              "hidden": len(inset["hidden"]), "site_items": site["counts"]["items"],
              "site_meshes": site["counts"]["meshes"], "site_triangles": site["counts"]["triangles"],
              "site_by_kind": site["counts"]["by_kind"]}
    seconds["total"] = round(time.perf_counter() - began, 3)
    build = {"dataset": dataset, "draw": key, "plan": copy.deepcopy(plan),
             "plan_draw": {"key": key, "scene_draw": record["scene_draw"], "storeys": record["storeys"]},
             "settings": site["settings"],
             "base": {"manifest": inset["base"]["manifest"], "manifest_sha256": inset["base"]["manifest_sha256"]},
             **entries, "counts": counts, "bytes": {**written, "total": sum(written.values())}, "seconds": seconds,
             "code": paths.code_hashes(*CODE_FILES),
             "versions": {"python": platform.python_version(), "numpy": np.__version__,
                          "usd-core": importlib.metadata.version("usd-core")}}
    data = m5_paths.record_bytes(build)
    paths.write_new(files["build"], data)
    return {"draw": key, "folder": paths.posix(folder), "site": paths.posix(files["site_usd"]),
            "inset": paths.posix(files["inset_usd"]), "flat": paths.posix(files["flat_usd"]),
            "record": paths.posix(files["build"]), "manifests": manifests,
            "bytes": sum(written.values()) + len(data), "counts": counts,
            "seconds": round(time.perf_counter() - began, 3)}


# ------------------------------------------------------------------------------------------------ reading back

def _same(a, b: str) -> bool:
    """True when a is a str that names the file b (os.path.normcase of both absolute paths)."""
    return isinstance(a, str) and os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def load_built(dataset: str, plan_draw: dict, out_root: str | None = None) -> dict:
    """The M5 build of the plan draw plan_draw (the plan's draw record) of dataset from draw_folder(dataset, its key,
    out_root), checked before a session (module docstring): built, or ValueError naming the draw (TypeError for a
    plan draw that is not a dict). Its first checks are m5_paths.read_build's, which render_list.main also makes
    before start(). Nothing is written."""
    head = m5_paths.read_build(dataset, plan_draw, stages_root() if out_root is None else out_root)
    key, folder, rename, build = head["key"], head["folder"], head["rename"], head["build"]
    files = _files(folder)
    record = build["content"]
    settings = _settings()
    if record.get("settings") != settings:
        raise ValueError(f"draw {key}: built with the settings {record.get('settings')!r}, not M5's {settings!r}")
    entry = record.get("base")
    if not (isinstance(entry, dict) and isinstance(entry.get("manifest"), str)):
        raise ValueError(f"draw {key}: {build['path']} names no base manifest")
    built = {"dataset": dataset, "draw": key, "folder": paths.posix(folder), "plan_draw": copy.deepcopy(plan_draw),
             "build": build, "base": m5_paths.read_record(entry["manifest"], key, "base manifest")}
    named = [("site", files["site_json"], files["site_usd"])]
    named += [(flavour, files[f"{flavour}_manifest"], files[f"{flavour}_usd"]) for flavour in FLAVOURS]
    for name, path, usd in named:
        found = m5_paths.read_record(path, key, f"{name} manifest")
        entry = record.get(name)
        if not (isinstance(entry, dict) and _same(entry.get("manifest"), path) and _same(entry.get("usd"), usd)
                and entry.get("manifest_sha256") == found["sha256"]):
            raise ValueError(f"draw {key}: {found['path']} is not the {name} manifest that {build['path']} hashes; "
                             f"{rename}")
        built[name] = {**found, "usd": paths.posix(usd), "usd_sha256": entry.get("usd_sha256")}
    if built["base"]["sha256"] != record["base"].get("manifest_sha256"):
        raise ValueError(f"draw {key}: its base manifest {built['base']['path']} has the sha256 "
                         f"{built['base']['sha256']}, not the {record['base'].get('manifest_sha256')} of its build")
    _check_site(key, built["site"], plan_draw, settings, rename)
    bases, today = {}, paths.code_hashes(*draw_usd.CODE_FILES)
    for flavour in FLAVOURS:
        _check_stage(key, dataset, flavour, built[flavour], built, plan_draw, bases, today, rename)
    built["scene_id"] = built["base"]["content"].get("scene_id")
    built["settings"] = built["site"]["content"]["settings"]
    return {name: built[name] for name in ("dataset", "draw", "folder", "plan_draw", "scene_id", "settings", "build",
                                           "base", "site", "inset", "flat")}


def _check_site(key: str, site: dict, plan_draw: dict, settings: dict, rename: str) -> None:
    """ValueError naming the draw unless site.json is the site layer of the draw (its draw and scene_draw the plan
    draw's), with M5's settings and today's site_usd.CODE_FILES, and site.usdc still has the sha256 that it records."""
    content = site["content"]
    if content.get("draw") != key or content.get("scene_draw") != plan_draw["scene_draw"]:
        raise ValueError(f"draw {key}: {site['path']} is not the site layer of this plan draw; {rename}")
    if content.get("settings") != settings:
        raise ValueError(f"draw {key}: {site['path']} holds the settings {content.get('settings')!r}, not M5's "
                         f"{settings!r}")
    today = paths.code_hashes(*site_usd.CODE_FILES)
    if content.get("code") != today:
        code = content.get("code") if isinstance(content.get("code"), dict) else {}
        changed = sorted(name for name in {*code, *today} if code.get(name) != today.get(name))
        raise ValueError(f"draw {key}: its site layer was written by other code than today's site_usd.CODE_FILES "
                         f"({', '.join(changed)}); {rename}")
    if not _same(content.get("usd"), site["usd"]) or content.get("usd_sha256") != site["usd_sha256"]:
        raise ValueError(f"draw {key}: {site['path']} names the site layer {content.get('usd')!r}, not "
                         f"{site['usd']} with the sha256 that {BUILD_NAME} records; {rename}")


def _check_stage(key: str, dataset: str, flavour: str, stage: dict, built: dict, plan_draw: dict, bases: dict,
                 today: dict, rename: str) -> None:
    """ValueError naming the draw unless the stage manifest of flavour is current (load_built's rules)."""
    manifest = stage["content"]
    if (manifest.get("dataset"), manifest.get("draw"), manifest.get("flavour")) != (dataset, key, flavour):
        raise ValueError(f"draw {key}: {stage['path']} is not the {flavour} stage of {dataset}'s draw {key}")
    if not _same(manifest.get("usd"), stage["usd"]) or manifest.get("usd_sha256") != stage["usd_sha256"]:
        raise ValueError(f"draw {key}: {stage['path']} names the stage file {manifest.get('usd')!r}, not "
                         f"{stage['usd']} with the sha256 that {BUILD_NAME} records; {rename}")
    site, base = manifest.get("site"), manifest.get("base")
    if not (isinstance(site, dict) and _same(site.get("manifest"), built["site"]["path"])
            and site.get("manifest_sha256") == built["site"]["sha256"]):
        raise ValueError(f"draw {key}: its {flavour} stage names another site layer than {built['site']['path']}; "
                         f"{rename}")
    if not (isinstance(base, dict) and _same(base.get("manifest"), built["base"]["path"])
            and base.get("manifest_sha256") == built["base"]["sha256"]):
        raise ValueError(f"draw {key}: its {flavour} stage names another base manifest than {built['base']['path']}")
    reason = render_frames._stale(manifest, stage["usd"], flavour, [plan_draw], bases)
    if reason is not None:
        raise ValueError(f"draw {key}: its M5 {flavour} stage is stale: {reason}; {rename}")
    if manifest.get("code") != today:
        raise ValueError(f"draw {key}: its {flavour} stage records other code hashes than today's "
                         f"draw_usd.CODE_FILES; {rename}")
    if manifest.get("look") != SETTINGS["look"]:
        raise ValueError(f"draw {key}: its {flavour} stage selects the look {manifest.get('look')!r}, not "
                         f"{SETTINGS['look']!r}")
    if manifest.get("effective") != _effective_of(plan_draw["storeys"]):
        raise ValueError(f"draw {key}: the effective states of its {flavour} stage are not the plan's storey records' "
                         f"{', '.join(STOREY_STATES)}; {rename}")


def path_value(built: dict) -> dict[str, int]:
    """{prim path: value in inst.png} of a build (load_built's): the base manifest's, then the inset manifest's (the
    draw's parts and the site meshes); ValueError naming the draw for the defects of the module docstring."""
    key = built["draw"]
    base, inset, flat, site = (built[name]["content"].get("path_value") for name in ("base", "inset", "flat", "site"))
    if not all(isinstance(values, dict) for values in (base, inset, flat, site)):
        raise ValueError(f"draw {key}: a manifest of the build holds no path_value")
    if flat != inset:
        raise ValueError(f"draw {key}: its inset and flat stage manifests name other prims or values")
    missing = sorted(path for path, value in site.items() if inset.get(path) != value)
    if missing:
        raise ValueError(f"draw {key}: site.json's values of {', '.join(missing[:5])} are not the draw manifest's")
    shared = sorted(set(base) & set(inset))
    if shared:
        raise ValueError(f"draw {key}: the base manifest and the draw manifest both name {', '.join(shared[:5])}")
    values = {**base, **inset}
    bad = sorted(path for path, value in values.items()
                 if type(value) is not int or not 0 <= value <= site_usd.MAX_VALUE)
    if bad:
        raise ValueError(f"draw {key}: {', '.join(bad[:5])} have no value from 0 to {site_usd.MAX_VALUE}")
    return values


# ------------------------------------------------------------------------------------------------ the command line

def _name(text: str) -> str:
    """--plan and --draws: a name that m5_paths.check_name accepts (argparse.ArgumentTypeError otherwise)."""
    try:
        return m5_paths.check_name(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """--plan NAME (required) and --draws K [K ...] (the plan's draws to build, all by default)."""
    ap = argparse.ArgumentParser(description="Build M5's realistic stages (site layer, inset and flat stage over M3's "
                                             "base scene) for the draws of a samedata plan that have none yet, into "
                                             "D:/isaac/out/m5/stages/<dataset>/<draw>/.")
    ap.add_argument("--plan", required=True, type=_name, help="a plan of work/out/samedata/plans, e.g. proto1213")
    ap.add_argument("--draws", nargs="+", type=_name, help="only these draws of the plan, e.g. c040_d02 c072_d05")
    return ap.parse_args(argv)


def _record_path(folder: str, stem: str) -> str:
    """folder/<stem>.json, or folder/<stem>-<n>.json with the first n from 1 whose file does not exist yet."""
    path, n = os.path.join(folder, f"{stem}.json"), 0
    while os.path.lexists(path):
        n += 1
        path = os.path.join(folder, f"{stem}-{n}.json")
    return path


def main(argv: list[str] | None = None) -> int:
    """Build the missing draws of --plan (or of --draws) into stages_root(), keep the fresh ones and refuse any other
    existing draw folder (module docstring); every draw is checked before anything is written. Returns 0."""
    args = parse_args(argv)
    began = time.perf_counter()
    plan, plan_sha256 = read_plan(args.plan)
    dataset = plan["dataset"]
    keys = [d["key"] for d in plan["draws"]]
    wanted = list(dict.fromkeys(args.draws)) if args.draws else keys
    unknown = [k for k in wanted if k not in keys]
    if unknown:
        raise ValueError(f"plan {args.plan} has no draw {paths.joined(unknown)}")
    draws = [d for d in plan["draws"] if d["key"] in wanted]
    root = _root(None)
    todo, kept = [], []
    for d in draws:
        folder = draw_folder(dataset, d["key"])
        if not os.path.lexists(folder):
            todo.append(d)
            continue
        try:
            load_built(dataset, d)
        except ValueError as error:            # an existing draw folder is never rebuilt in place
            text, rename = str(error), paths.rename_text(folder)
            raise FileExistsError(text if rename in text else f"{text}; {rename}") from None
        kept.append(d["key"])
    pkg = scene_pkg.load_scene(os.path.join(paths.SCENES_DIR, paths.SCENE_ID))
    for d in todo:                             # the storey records of every draw to build are the port's states
        draw_usd._effective(pkg, draw_record(dataset, d))
    records = m5_paths.m5_folder("records", "stages")
    paths.check_writable(os.path.join(records, f"{args.plan}.json"))
    made = []
    for d in todo:
        one = build_draw(dataset, d, plan={"name": plan["name"], "sha256": plan_sha256})
        made.append(one)
        c = one["counts"]
        print(f"{one['draw']}: built in {one['seconds']:.1f} s, {c['part_prims']} part prims, {c['hidden']} hidden "
              f"bodies, {c['site_items']} site items in {c['site_meshes']} meshes, {one['bytes'] / 1e6:.1f} MB",
              flush=True)
    for key in kept:
        print(f"{key}: built earlier and fresh, kept", flush=True)
    total_bytes = sum(one["bytes"] for one in made)
    per_draw = [one["seconds"] for one in made]
    by_class = {}
    for one in made:
        for name, n in one["counts"]["by_class"].items():
            by_class[name] = by_class.get(name, 0) + n
    totals = {"draws_built": len(made), "draws_kept": len(kept), "bytes": total_bytes,
              "part_prims": sum(one["counts"]["part_prims"] for one in made), "by_class": by_class,
              "hidden": sum(one["counts"]["hidden"] for one in made),
              "site_items": sum(one["counts"]["site_items"] for one in made),
              "site_meshes": sum(one["counts"]["site_meshes"] for one in made),
              "seconds_per_draw": ({"min": min(per_draw), "mean": round(sum(per_draw) / len(per_draw), 3),
                                    "max": max(per_draw)} if per_draw else None)}
    seconds = round(time.perf_counter() - began, 3)
    run = {"plan": {"name": plan["name"], "sha256": plan_sha256}, "dataset": dataset, "root": paths.posix(root),
           "base": paths.posix(BASE_MANIFEST), "settings": _settings(), "draws": wanted,
           "built": [{"draw": one["draw"], "folder": one["folder"], "record": one["record"],
                      "manifests": one["manifests"], "bytes": one["bytes"], "seconds": one["seconds"],
                      "counts": one["counts"]} for one in made],
           "kept": kept, "totals": totals, "seconds": seconds, "code": paths.code_hashes(*CODE_FILES),
           "versions": {"python": platform.python_version(), "numpy": np.__version__,
                        "usd-core": importlib.metadata.version("usd-core")}}
    paths.make_folder(records)
    path = _record_path(records, f"{args.plan}_{time.strftime('%Y%m%d-%H%M%S')}")
    paths.write_new(path, m5_paths.record_bytes(run))
    classes = paths.joined([f"{n} {name}" for name, n in by_class.items()]) if by_class else "none"
    kept_text = (f"; the {len(kept)} draws built earlier ({paths.joined(kept)}) were found fresh and kept" if kept
                 else "")
    timing = (f" (per draw {totals['seconds_per_draw']['min']:.1f} to {totals['seconds_per_draw']['max']:.1f} s, "
              f"mean {totals['seconds_per_draw']['mean']:.1f} s)" if per_draw else "")
    paths.log_line(f"The M5 stages (m5_stages.py) of plan {plan['name']} (sha256 {plan_sha256[:16]}) were built for "
                   f"{len(made)} of its {len(draws)} selected draws of {dataset} in {paths.posix(root)}{kept_text}. "
                   f"Each new draw got a site layer and an inset and a flat stage over M3's base scene "
                   f"{paths.posix(BASE_MANIFEST)}, with the {SETTINGS['look']} look, no added kind shown and the "
                   f"floor dirt on. The new draws held {totals['part_prims']} part prims per flavour ({classes}), hid "
                   f"{totals['hidden']} element bodies and held {totals['site_items']} site items in "
                   f"{totals['site_meshes']} meshes; their files took {total_bytes / 1e6:.1f} MB, and the run took "
                   f"{seconds:.1f} s{timing}. Run record {paths.shown(path)}.")
    print(f"{plan['name']}: {len(made)} draws built and {len(kept)} kept in {paths.posix(root)}, "
          f"{total_bytes / 1e6:.1f} MB in {seconds:.1f} s; run record {paths.shown(path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
