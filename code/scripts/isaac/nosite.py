"""The no-site layer (M5 Task 24, design 5.12): a draw's built stages without the browser's site items.

Design 5.12 renders every view with and without site content. Site content is the browser's site items
(clutter.page_layout): material stacks and workers, the classes material (11) and worker (12), and prop stacks, of
which none occur. The building and its construction elements stay, the standing shores (class 9) among them, and the
surfaces behind a removed item are rendered, not masked. The label passes flat_nosite and tie_nosite open this layer
over the flat and the inset stage, and the colour sets varied_nosite, single_nosite and even_nosite open it under their
light and material layers over the inset stage (design 5.12's passes, which render_list opens after M5 Task 25), so
the one layer serves both stages. The no-site passes open no people layer.

write_layer(out_path, built) writes the layer of one draw, an .usda without sublayers, for a build that
m5_stages.load_built has read back. site_usd writes the browser's site items under site_usd.GROUP_PATHS["browser"]
(/World/Site/Browser), in one Xform scope <group>/<kind> per kind with items, and M3's added kinds
(site_extra.ADDED_KINDS) under /World/Site/Added in scopes that it makes invisible, since M5's settings show none of
them (m5_stages.SETTINGS). The layer holds an over with visibility "invisible" and nothing else on each browser kind
scope that site.json names (scopes(site)), as site_usd hides the added kinds, and plain overs of /World, /World/Site
and /World/Site/Browser above them. Every item, model, figure and mesh under a hidden scope then computes invisible,
while no label, value, binding, type or prim is authored, so the no-site label passes keep the build's path_value.

Checks. Before anything is written, write_layer refuses an out_path that is not an .usda (ValueError), a place that
paths.check_writable refuses (PermissionError) and an existing out_path (FileExistsError with the rename instruction);
and, naming the draw (ValueError): a site.json that scopes(site) refuses, a kind scope that the inset or the flat
stage does not define (a missing scope), and a site mesh that no hidden scope covers. A site mesh is
every gprim under site_usd.SITE_PATH and every imageable prim labelled with a class of SITE_CLASSES, wherever it lies
(in the built stages, meshes). With the layer over each stage, each must compute invisible, so that a mesh outside
every kind scope, a kind that site.json leaves out, an added kind's scope that the stage shows and a material or worker
mesh outside the site are refused.

The layer is authored through an in-memory stage whose root layer sublayers it over the inset stage (read through
paths.check_allowed), with the edit target on the layer, as plain_site.py authors its layer; a second in-memory stage
sublayers the same layer over the flat stage, and both are checked as they compose. Its text (Sdf's ExportToString,
LF) names no file, so the same build gives the same bytes in any folder; it is written new through paths.write_new
after paths.make_folder, and never saved.

Interface:
    FORMAT = "m5-nosite/1", LAYER_SUFFIX = ".usda", FLAVOURS = ("inset", "flat"), SITE_CLASSES = ("material",
        "worker"), CODE_FILES.
    scopes(site) -> list[dict]: the browser kind scopes of site.json's content site, {"kind", "scope", "items"}, in
        clutter.CLUTTER_KINDS order: each kind with one or more items in the group "browser", with its scope
        <group>/<kind>, which site.json's groups must name. ValueError for an item that is neither of a browser kind
        in the group "browser" nor of an added kind, and for a browser kind whose scope site.json's groups name
        otherwise (a kind without items has none).
    write_layer(out_path, built) -> dict: the record {"format", "dataset", "draw", "layer" {"path", "sha256",
        "bytes"}, "stages" {"inset", "flat"} (each {"path", "sha256"}: the stage files it was checked against),
        "site" {"manifest", "manifest_sha256"}, "build" {"path", "sha256"}, "hidden" [the scope paths], "kinds"
        [their kinds], "added" {added kind: items} (site.json's items of M3's added kinds, which their own scopes
        hide), "counts" {"scopes", "items" (of the hidden kinds), "meshes" (the gprims under the hidden scopes in the
        inset stage), "by_class" (their class labels), "by_kind" (items per hidden kind)}, "code", "versions"}.
The module runs in the project environment (usd-core).
"""
from __future__ import annotations

import collections
import importlib.metadata
import os
import platform

from pxr import Sdf, Usd, UsdGeom

import clutter
import paths
import scene_usd
import site_extra
import site_usd

FORMAT = "m5-nosite/1"                         # the record's format
LAYER_SUFFIX = ".usda"                         # the layer is text
FLAVOURS = ("inset", "flat")                   # the build's stages that the one layer serves (m5_stages.FLAVOURS)
SITE_CLASSES = ("material", "worker")          # design 5.12: site content's classes, 11 and 12 of labels.CLASSES
# nosite.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("nosite.py", "clutter.py", "paths.py", "scene_usd.py", "site_extra.py", "site_usd.py", "figures.py",
              "labels.py", "look.py", "pbr.py", "shapes.py", "site_models.py", "jsnum.py", "parts.py", "states.py",
              "meshes.py", "inset.py", "scene_pkg.py")


def scopes(site: dict) -> list[dict]:
    """The browser kind scopes of site.json's content site that the layer hides (module docstring), in
    clutter.CLUTTER_KINDS order; ValueError for an item of another group or kind and for a scope that site.json's
    groups name otherwise."""
    group = site_usd.GROUP_PATHS["browser"]
    items = collections.Counter()
    for item in site["items"]:
        kind = item.get("kind")
        if kind in site_extra.ADDED_KINDS:
            continue
        if item.get("group") != "browser" or kind not in clutter.CLUTTER_KINDS:
            raise ValueError(f"site item {item.get('id')!r}: a {kind!r} item of the group {item.get('group')!r} is "
                             f"neither of a kind that the browser places nor of an added kind")
        items[kind] += 1
    kinds = site["groups"]["browser"]["kinds"]
    found = []
    for kind in clutter.CLUTTER_KINDS:
        entry = kinds.get(kind)
        named = entry.get("path") if isinstance(entry, dict) else None
        scope = f"{group}/{kind}" if items[kind] else None
        if named != scope:
            raise ValueError(f"site.json's groups give the browser kind {kind} the scope {named!r}, not {scope!r} of "
                             f"its {items[kind]} items")
        if scope is not None:
            found.append({"kind": kind, "scope": scope, "items": items[kind]})
    return found


def _composed(overlay: Sdf.Layer, stage_file: str) -> Usd.Stage:
    """An in-memory stage whose root layer sublayers overlay over the stage file stage_file (read through
    paths.check_allowed), as render_list's root layers compose the overlays of a pass over a draw stage."""
    stage = Usd.Stage.CreateInMemory()
    stage.GetRootLayer().subLayerPaths.append(overlay.identifier)
    stage.GetRootLayer().subLayerPaths.append(paths.posix(paths.check_allowed(stage_file)))
    return stage


def _site_mesh(prim: Usd.Prim) -> bool:
    """True for a site mesh (module docstring): a gprim under site_usd.SITE_PATH, or an imageable prim labelled with a
    class of SITE_CLASSES."""
    if prim.IsA(UsdGeom.Gprim) and str(prim.GetPath()).startswith(site_usd.SITE_PATH + "/"):
        return True
    return prim.IsA(UsdGeom.Imageable) and any(cls in SITE_CLASSES for cls in scene_usd.class_label(prim))


def _shown(stage: Usd.Stage) -> list[str]:
    """The paths of the composed stage's site meshes that compute visible, sorted (instance proxies included)."""
    return sorted(str(prim.GetPath()) for prim in stage.Traverse(Usd.TraverseInstanceProxies())
                  if _site_mesh(prim) and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible)


def write_layer(out_path, built) -> dict:
    """Write the no-site layer of the build built (m5_stages.load_built's) as the new file out_path and return its
    record (module docstring). Every refusal comes before anything is written."""
    out_path = os.path.abspath(os.fspath(out_path))
    shown = paths.posix(out_path)
    if os.path.splitext(out_path)[1] != LAYER_SUFFIX:
        raise ValueError(f"{shown}: the no-site layer is written as text, an {LAYER_SUFFIX} file")
    if os.path.lexists(paths.check_writable(out_path)):
        raise FileExistsError(f"{shown} exists; {paths.rename_text(shown)}")
    key = built["draw"]
    site = built["site"]["content"]
    try:
        found = scopes(site)
    except ValueError as error:
        raise ValueError(f"draw {key}: {error}") from None
    overlay = Sdf.Layer.CreateAnonymous(LAYER_SUFFIX)
    stages = {flavour: _composed(overlay, built[flavour]["usd"]) for flavour in FLAVOURS}
    for flavour, stage in stages.items():
        for e in found:
            prim = stage.GetPrimAtPath(e["scope"])
            if not (prim and prim.IsDefined() and prim.IsA(UsdGeom.Imageable)):
                raise ValueError(f"draw {key}: the {flavour} stage holds no kind scope {e['scope']} for the site's "
                                 f"{e['items']} {e['kind']} items")
    inset = stages["inset"]
    inset.SetEditTarget(Usd.EditTarget(overlay))
    for e in found:
        UsdGeom.Imageable(inset.GetPrimAtPath(e["scope"])).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    for flavour, stage in stages.items():      # the flat stage composes the same layer
        left = _shown(stage)
        if left:
            more = f" and {len(left) - 5} more" if len(left) > 5 else ""
            raise ValueError(f"draw {key}: with the no-site layer over its {flavour} stage, the site meshes "
                             f"{', '.join(left[:5])}{more} still compute visible: no hidden scope covers them")
    meshes, by_class = 0, collections.Counter()
    for e in found:
        for prim in Usd.PrimRange(inset.GetPrimAtPath(e["scope"]), Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Gprim):
                meshes += 1
                by_class.update(scene_usd.class_label(prim))
    data = overlay.ExportToString().encode("utf-8")
    paths.make_folder(os.path.dirname(out_path))
    paths.write_new(out_path, data)
    kinds = collections.Counter(item.get("kind") for item in site["items"])
    return {"format": FORMAT, "dataset": built["dataset"], "draw": key,
            "layer": {"path": shown, "sha256": paths.sha256(data), "bytes": len(data)},
            "stages": {flavour: {"path": built[flavour]["usd"], "sha256": built[flavour]["usd_sha256"]}
                       for flavour in FLAVOURS},
            "site": {"manifest": built["site"]["path"], "manifest_sha256": built["site"]["sha256"]},
            "build": {"path": built["build"]["path"], "sha256": built["build"]["sha256"]},
            "hidden": [e["scope"] for e in found], "kinds": [e["kind"] for e in found],
            "added": {kind: kinds[kind] for kind in site_extra.ADDED_KINDS if kinds[kind]},
            "counts": {"scopes": len(found), "items": sum(e["items"] for e in found), "meshes": meshes,
                       "by_class": dict(sorted(by_class.items())),
                       "by_kind": {e["kind"]: e["items"] for e in found}},
            "code": paths.code_hashes(*CODE_FILES),
            "versions": {"python": platform.python_version(), "usd-core": importlib.metadata.version("usd-core")}}
