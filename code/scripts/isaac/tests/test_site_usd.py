"""M3 Task 12: the site layers (site_usd.py) and the draw stages over them (draw_usd.py): the browser's site content
and the added kinds as labelled meshes under /World/Site, their materials in the look variants, the switches of the
added kinds and the floor dirt, and the flavours that sublayer the site layer over the base."""
import collections
import json
import math
import os

import numpy as np
import pytest
from pxr import Sdf, Tf, Usd, UsdGeom, UsdShade

import clutter
import draw_usd as D
import look
import parts
import paths as P
import pbr
import scene_pkg as S
import scene_usd as U
import site_extra
import site_models
import site_usd as SU
from conftest import (CLUTTER_SCENE_SEED, NEEDS_SCENE, clutter_scene, needs_dataset, site_draw, write_pbr_sets,
                      write_site_package, write_texture_sets)

SITE_FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "site_digest.json")
DRAW_FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "draw_digest.json")
LAYOUT_FIELDS = ("id", "kind", "subkind", "storey", "cls", "obb", "z0", "z1", "parts")


def write_variant(pkg, base, record, folder, variant, settings=None):
    """The site layer and both flavours of record in variant (VARIANT_SETTINGS, or settings) under folder:
    {"site": site.json, "inset": manifest, "flat": manifest}."""
    settings = D.VARIANT_SETTINGS[variant] if settings is None else settings
    eff = D._effective(pkg, record)
    drawn = parts.draw_parts(pkg, eff)
    site = SU.write_site(pkg, eff, drawn, record, os.path.join(folder, "site"), settings, base)
    site_json = os.path.join(folder, "site", SU.SITE_JSON)
    out = {"site": site}
    for flavour in D.FLAVOURS:
        out[flavour] = D.write_draw(pkg, base, record, os.path.join(folder, flavour), flavour, site_json,
                                    settings["look"])
    return out


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The site package's base (fake textures and a full fake realistic bake) and the site draw in both variants, and
    the deck draw in carryover, each with its site layer and both flavours."""
    root = tmp_path_factory.mktemp("site")
    pkg = S.load_scene(write_site_package(root / "pkg"))
    U.write_scene_usd(pkg, str(root / "base"), write_texture_sets(root / "textures"),
                      write_pbr_sets(root / "pbr", full=True))
    base = str(root / "base" / "manifest.json")
    out = {"pkg": pkg, "base": base, "root": root}
    for variant in ("carryover", "full"):
        out[variant] = write_variant(pkg, base, site_draw("site"), str(root / variant), variant)
    out["deck"] = write_variant(pkg, base, site_draw("deck", draw=1), str(root / "deck"), "carryover")
    return out


def page_of(built, name="site"):
    record = site_draw(name)
    eff = D._effective(built["pkg"], record)
    page = clutter.page_layout(built["pkg"], eff, record["scene_draw"])
    return page, site_extra.added_page_layout(page, eff)


def labelled(stage, root=SU.SITE_PATH) -> list:
    top = stage.GetPrimAtPath(root)
    return [p for p in Usd.PrimRange(top) if U.class_label(p)] if top else []


def test_site_layer_composes(built, tmp_path, monkeypatch):
    # usd-core opens the inset stage; each item Xform holds labelled meshes of its cls with cmp:host, cmp:kind,
    # cmp:subkind and cmp:group; /World/Site holds no unlabelled Mesh and no labelled Xform; a stand-in model with two
    # meshes of one key is refused
    site = built["full"]["site"]
    records = {item["id"]: item for item in site["items"]}
    stage = Usd.Stage.Open(built["full"]["inset"]["usd"])
    meshes = 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath(SU.SITE_PATH)):
        assert not prim.IsInstanceable(), prim.GetPath()
        if prim.GetTypeName() != "Mesh":
            assert U.class_label(prim) == [] and prim.GetTypeName() in ("Xform", "Scope"), prim.GetPath()
            continue
        host = prim.GetAttribute("cmp:host").Get()
        item = records.get(host) or next(i for i in site["items"] if host in i.get("prop_ids", ()))
        assert U.class_label(prim) == [item["cls"]], prim.GetPath()
        assert prim.GetAttribute("cmp:kind").Get() == item["kind"] and prim.GetAttribute("cmp:group").Get() == item[
            "group"]
        assert prim.GetAttribute("cmp:subkind").Get() == (item["subkind"] or "")
        assert prim.GetAttribute("cmp:subkind").GetTypeName() == Sdf.ValueTypeNames.Token
        assert prim.GetAttribute("cmp:host").GetTypeName() == Sdf.ValueTypeNames.Int
        parent = prim.GetParent()
        assert parent.GetName() == f"Item_{host:05d}" and parent.GetTypeName() == "Xform"
        assert prim.GetName().endswith(f"_v{item['wear']}")
        mesh = UsdGeom.Mesh(prim)
        assert mesh.GetSubdivisionSchemeAttr().Get() == "none" and mesh.GetDoubleSidedAttr().Get() is True
        assert mesh.GetOrientationAttr().Get() == "rightHanded" and mesh.GetNormalsInterpolation() == "faceVarying"
        assert UsdGeom.PrimvarsAPI(prim).GetPrimvar("st").GetInterpolation() == "faceVarying"
        meshes += 1
    assert meshes == site["counts"]["meshes"] > 0

    real = site_models.item_model

    def twice(item, side, scene_seed, clutter_seed):
        models = real(item, side, scene_seed, clutter_seed)
        return models + [models[0]]
    monkeypatch.setattr(site_models, "item_model", twice)
    with pytest.raises(ValueError, match="twice"):
        write_variant(built["pkg"], built["base"], site_draw("site"), str(tmp_path / "twice"), "carryover")
    assert not os.path.exists(tmp_path / "twice" / "site" / SU.SITE_JSON)


def test_site_values_and_labels(built):
    # every labelled site mesh has path_value id + 1, the meshes of one item share it, a prop field's props have their
    # own values (test_prop_field_items), the site's and the base's path_value share no path, and every value is at
    # most 65535
    site = built["full"]["site"]
    with open(built["base"], encoding="utf-8") as f:
        base = json.load(f)
    stage = Usd.Stage.Open(built["full"]["inset"]["usd"])
    by_host = collections.defaultdict(set)
    for prim in labelled(stage):
        path = str(prim.GetPath())
        host = prim.GetAttribute("cmp:host").Get()
        assert site["path_value"][path] == host + 1 <= 65535
        by_host[host].add(site["path_value"][path])
    assert all(len(values) == 1 for values in by_host.values())
    assert set(site["path_value"]) == {str(p.GetPath()) for p in labelled(stage)}
    assert not set(site["path_value"]) & set(base["path_value"])
    inset = built["full"]["inset"]
    assert {k: v for k, v in inset["path_value"].items() if k.startswith(SU.SITE_PATH)} == site["path_value"]


def test_prop_field_items():
    # a prop field's props (which the page never places: it skips every storey where one could stand) get an Xform
    # each, with the ids of page_layout's field_prop_ids, after every browser item, and models of their own parts
    scene = clutter_scene(0)
    eff = D.states.effective_for_draw(scene.elements, 2, ["formwork_deck", "concrete"], [], CLUTTER_SCENE_SEED)
    for seed in range(20):
        layout = clutter.clutter_layout(scene, eff, {"seed": seed, "density": 1.5, "exists": [9, 10], "firstId": 13})
        if any(it["kind"] == "prop_field" for it in layout.items):
            break
    nxt, ids = 13 + len(layout.items), {}
    for it in layout.items:
        if it["kind"] == "prop_field":
            n = math.ceil(len(it["parts"]) / clutter.PROP_PARTS)
            ids[it["id"]], nxt = list(range(nxt, nxt + n)), nxt + n
    page = clutter.PageLayout(layout, [], 13, [], scene, {"seed": seed, "sceneSeed": CLUTTER_SCENE_SEED}, ids)
    entries = SU.site_entries(page, clutter.Layout([], {}, seed, CLUTTER_SCENE_SEED, {}))
    fields = [e for e in entries if e.kind == "prop_field"]
    assert fields and [e.xform_id for e in fields] == [i for v in ids.values() for i in v]
    assert min(e.xform_id for e in fields) > max(it["id"] for it in layout.items)
    for e in fields:
        assert e.path == SU.item_path("browser", "prop_field", e.xform_id) and len(e.side.local) == clutter.PROP_PARTS
        assert e.item["id"] in ids and e.xform_id in ids[e.item["id"]]


def test_site_records_equal_layout(built):
    # site.json's items equal clutter.page_layout's browser items followed by site_extra.added_page_layout's, field for
    # field, and its groups and kinds carry the labels of clutter.KIND_TR and site_extra.ADDED_TR
    page, added = page_of(built)
    site = built["full"]["site"]
    expect = [(it, "browser") for it in page.layout.items] + [(it, "added") for it in added.items]
    assert len(site["items"]) == len(expect)
    for record, (it, group) in zip(site["items"], expect):
        assert record["group"] == group and {f: record[f] for f in LAYOUT_FIELDS} == json.loads(json.dumps(
            {f: it[f] for f in LAYOUT_FIELDS}))
    groups = site["groups"]
    assert groups["browser"]["label"] == "Şantiye nesneleri" and groups["added"]["label"] == "Eklenen nesneler"
    for kind, entry in groups["browser"]["kinds"].items():
        assert entry["label"] == clutter.KIND_TR[kind]
    for kind, entry in groups["added"]["kinds"].items():
        assert entry["label"] == site_extra.ADDED_TR[kind] and kind in site_extra.ADDED_KINDS
    assert list(groups["added"]["kinds"]) == list(site_extra.ADDED_KINDS)
    assert site["dirt"]["label"] == site_extra.ADDED_TR["dirt"]
    counts = collections.Counter(it["kind"] for it, _ in expect)
    for group in ("browser", "added"):
        for kind, entry in groups[group]["kinds"].items():
            assert entry["count"] == counts[kind] and (entry["path"] is None) == (counts[kind] == 0)


def test_switches_never_move(built, tmp_path):
    # site layers written with every added kind on and with every one off have equal items and site digests and differ
    # only in the kind scopes' visibility
    record = site_draw("site")
    on = {"look": "browser", "added": site_extra.ADDED_KINDS, "dirt": False}
    off = {"look": "browser", "added": (), "dirt": False}
    eff = D._effective(built["pkg"], record)
    drawn = parts.draw_parts(built["pkg"], eff)
    a = SU.write_site(built["pkg"], eff, drawn, record, str(tmp_path / "on"), on, built["base"])
    b = SU.write_site(built["pkg"], eff, drawn, record, str(tmp_path / "off"), off, built["base"])
    assert a["items"] == b["items"] and a["digest"] == b["digest"]
    layers = [Sdf.Layer.FindOrOpen(str(tmp_path / name / SU.SITE_NAME)) for name in ("on", "off")]
    differ = []

    def walk(path):
        specs = [layer.GetObjectAtPath(path) for layer in layers]
        if isinstance(specs[0], Sdf.PrimSpec):
            for name in specs[0].nameChildren.keys():
                walk(path.AppendChild(name))
            for name in set(specs[0].properties.keys()) | set(specs[1].properties.keys()):
                pa, pb = (s.properties.get(name) for s in specs)
                va = pa.default if pa is not None and hasattr(pa, "default") else None
                vb = pb.default if pb is not None and hasattr(pb, "default") else None
                if va != vb:
                    differ.append((str(path), name))
    walk(Sdf.Path(SU.SITE_PATH))
    kinds = {kind for kind, entry in a["groups"]["added"]["kinds"].items() if entry["path"]}
    assert sorted(differ) == sorted((f"{SU.GROUP_PATHS['added']}/{kind}", "visibility") for kind in kinds)


def test_added_hidden_in_carryover(built):
    # carryover: every added kind scope computes invisible, the browser group visible; full: all visible
    for variant, hidden in (("carryover", True), ("full", False)):
        stage = Usd.Stage.Open(built[variant]["inset"]["usd"])
        groups = built[variant]["site"]["groups"]
        for kind, entry in groups["added"]["kinds"].items():
            if entry["path"]:
                visibility = UsdGeom.Imageable(stage.GetPrimAtPath(entry["path"])).ComputeVisibility()
                assert visibility == ("invisible" if hidden else "inherited"), (variant, kind)
                assert entry["on"] is not hidden
        for kind, entry in groups["browser"]["kinds"].items():
            if entry["path"]:
                assert UsdGeom.Imageable(stage.GetPrimAtPath(entry["path"])).ComputeVisibility() == "inherited"


def test_dirt_bindings(built):
    # late round 2: with dirt off every slab mesh binds /World/Looks/slab (the base's binding), with dirt on
    # /World/Looks/slab_dirt_<k> of dirt_slabs, whole; site.json's dirt record names every slab mesh of the base under
    # "meshes" in both variants (dirt_meshes), and a session-layer switch of the meshes' bindings recomposes no prim
    page, _ = page_of(built)
    record = site_draw("site")
    seeds = record["scene_draw"]["seeds"]
    levels = site_extra.dirt_slabs(page.scene, seeds["clutter"], seeds["geometry"])
    with open(built["base"], encoding="utf-8") as f:
        base = json.load(f)
    slabs = {e["path"]: e["id"] for e in base["elements"] if e["role"] == "slab"}
    assert slabs and SU.dirt_meshes(base) == slabs and "floor_subsets" not in base
    for variant, dirt in (("carryover", False), ("full", True)):
        stage = Usd.Stage.Open(built[variant]["flat"]["usd"])
        site = built[variant]["site"]
        assert site["dirt"]["default"] is dirt and "subsets" not in site["dirt"]
        assert set(site["dirt"]["meshes"]) == set(slabs)
        for path, slab in slabs.items():
            expect = f"/World/Looks/slab_dirt_{levels[slab]}" if dirt else "/World/Looks/slab"
            bound = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).ComputeBoundMaterial()[0]
            assert str(bound.GetPath()) == expect, (variant, path)
            assert site["dirt"]["meshes"][path] == {"off": "/World/Looks/slab",
                                                    "on": f"/World/Looks/slab_dirt_{levels[slab]}"}
            assert site["dirt"]["slabs"][str(slab)] == levels[slab]
    stage = Usd.Stage.Open(built["carryover"]["inset"]["usd"])
    session = stage.GetSessionLayer()
    entries = built["carryover"]["site"]["dirt"]["meshes"]
    for path in entries:                                  # the switch's overs, made once when a scene is opened
        Sdf.CreatePrimInLayer(session, path).specifier = Sdf.SpecifierOver
    resynced = []
    listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged, lambda notice, sender: resynced.extend(
        notice.GetResyncedPaths()), stage)
    with Sdf.ChangeBlock():
        for path, entry in entries.items():
            rel = Sdf.RelationshipSpec(session.GetPrimAtPath(path), "material:binding", custom=False)
            rel.targetPathList.explicitItems = [Sdf.Path(entry["on"])]
    listener.Revoke()
    assert not [p for p in resynced if p.IsPrimPath()]
    path = next(iter(entries))
    bound = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).ComputeBoundMaterial()[0]
    assert str(bound.GetPath()) == entries[path]["on"]


def test_dirt_needs_slab_meshes(built, tmp_path, monkeypatch):
    # with the dirt on and no slab mesh in the base, write_site stops before anything is written (no silent empty
    # dirt record); dirt_meshes takes the slab elements of a base manifest only
    assert SU.dirt_meshes({"elements": [{"id": 3, "path": "/A", "role": "column"},
                                        {"id": 4, "path": "/B", "role": "slab"}]}) == {"/B": 4}
    monkeypatch.setattr(SU, "dirt_meshes", lambda base: {})
    record = site_draw("site")
    eff = D._effective(built["pkg"], record)
    out = tmp_path / "site"
    with pytest.raises(ValueError, match="slab"):
        SU.write_site(built["pkg"], eff, parts.draw_parts(built["pkg"], eff), record, str(out),
                      SU.VARIANT_SETTINGS["full"], built["base"])
    assert not out.exists()


def network(stage, path) -> dict:
    out = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
        props = {}
        for attr in prim.GetAttributes():
            if not attr.HasAuthoredValue() and not attr.GetConnections():
                continue
            value = attr.Get()
            props[attr.GetName()] = (value.path if isinstance(value, Sdf.AssetPath) else value,
                                     [str(c).replace(path, "", 1) for c in attr.GetConnections()])
        out[str(prim.GetPath()).replace(path, "", 1)] = (prim.GetTypeName(), props)
    return out


def test_parts_browser_look_equals_m2(built):
    # under the selection "browser", every /World/Looks/<set>_<key> of a synthetic draw stage composes the shader
    # inputs, connections and file paths that M2's _stage writes outside a variant
    with open(built["base"], encoding="utf-8") as f:
        textures = U.load_textures(json.load(f)["textures"]["path"])
    stage = Usd.Stage.Open(built["deck"]["inset"]["usd"])
    keys = [key for key in look.MATERIALS if key not in D.BASE_KEYS and stage.GetPrimAtPath(D.material_path(key))]
    assert keys
    ref = Usd.Stage.CreateInMemory()
    for key in keys:
        material = look.MATERIALS[key]
        U.define_material(ref, D.material_path(key), textures["sets"][material.set], material)
        assert network(stage, D.material_path(key)) == network(ref, D.material_path(key)), key


def test_look_selection(built):
    # the stage's root layer selects VARIANT_SETTINGS[variant]["look"]; a session-layer selection overrides it;
    # site.usdc's spec of /World/Looks holds no variant selection
    for variant in ("carryover", "full"):
        manifest = built[variant]["inset"]
        assert manifest["look"] == D.VARIANT_SETTINGS[variant]["look"]
        layer = Sdf.Layer.FindOrOpen(manifest["usd"])
        assert layer.GetPrimAtPath("/World/Looks").variantSelections["look"] == manifest["look"]
        stage = Usd.Stage.Open(manifest["usd"])
        vset = stage.GetPrimAtPath("/World/Looks").GetVariantSets().GetVariantSet("look")
        other = "realistic" if manifest["look"] == "browser" else "browser"
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            vset.SetVariantSelection(other)
        assert vset.GetVariantSelection() == other
        site_layer = Sdf.Layer.FindOrOpen(built[variant]["site"]["usd"])
        assert "look" not in site_layer.GetPrimAtPath("/World/Looks").variantSelections


def test_flavours_share_site(built):
    # the inset and flat manifests name the same site manifest and sha256, and their parts differ only in the panels
    for case in ("full", "deck"):
        inset, flat = built[case]["inset"], built[case]["flat"]
        assert inset["site"] == flat["site"] and inset["site"]["manifest"].endswith("/site/site.json")
        a, b = inset["digest"], flat["digest"]
        assert list(a) == list(b)
        for path in a:
            same = {f: a[path][f] for f in ("class", "host", "value")} == {f: b[path][f] for f in ("class", "host",
                                                                                                  "value")}
            assert same and ((a[path]["points_sha256"] != b[path]["points_sha256"]) == path.endswith("/panel")), path
        assert inset["counts"] == flat["counts"] and inset["hidden"] == flat["hidden"]


def test_site_digest_fixture(built):
    # the synthetic draws' site digests equal tests/data/site_digest.json; draw_digest.json still holds for the parts
    with open(SITE_FIXTURE, encoding="utf-8") as f:
        fixture = json.load(f)
    assert fixture == {f"{case}/{variant}": built[key]["site"]["digest"] for case, variant, key in
                       (("site", "carryover", "carryover"), ("site", "full", "full"), ("deck", "carryover", "deck"))}
    for case in ("carryover", "full", "deck"):
        assert SU.site_digest(built[case]["site"]["usd"]) == built[case]["site"]["digest"]
    with open(DRAW_FIXTURE, encoding="utf-8") as f:
        assert json.load(f)                               # M2's parts digests, which test_draw_usd pins


def test_deck_hosts(built):
    # the split slab part of count 0 appears in deck_hosts with the role "slab"
    for flavour in D.FLAVOURS:
        hosts = built["deck"][flavour]["deck_hosts"]
        assert hosts == {"5": "slab", "6": "slab"}
        assert built["pkg"].elements[6].count == 0


@NEEDS_SCENE
@needs_dataset("gercekci-v2")
def test_real_draw_site(tmp_path):
    # draw c052_d09: the first browser item id is 1320 and the items equal page_layout's of its scene_draw
    import frame_ref
    pkg = S.load_scene(os.path.join(P.SCENES_DIR, P.SCENE_ID))
    record = frame_ref.select_draws(os.path.join(P.DATASETS_DIR, "gercekci-v2"), ["c052_d09"])[0]
    U.write_scene_usd(pkg, str(tmp_path / "base"), write_texture_sets(tmp_path / "textures"),
                      write_pbr_sets(tmp_path / "pbr", full=True))
    eff = D._effective(pkg, record)
    site = SU.write_site(pkg, eff, parts.draw_parts(pkg, eff), record, str(tmp_path / "site"),
                         D.VARIANT_SETTINGS["carryover"], str(tmp_path / "base" / "manifest.json"))
    page = clutter.page_layout(pkg, eff, record["scene_draw"])
    browser = [it for it in site["items"] if it["group"] == "browser"]
    assert browser[0]["id"] == 1320 == page.first_id and len(browser) == len(page.layout.items)
    for record_, it in zip(browser, page.layout.items):
        assert {f: record_[f] for f in LAYOUT_FIELDS} == json.loads(json.dumps({f: it[f] for f in LAYOUT_FIELDS}))


def test_probe_dirt_switch_on_the_full_stage(built):
    # the probe's floor dirt switch (probe_site.set_dirt and dirt_slabs, late round 2) on the written full stage: off
    # binds every dirt slab mesh to /World/Looks/slab and reads back, on binds slab_dirt_<k> again, and the slabs keep
    # their class label throughout
    import probe_site
    site = built["full"]["site"]
    stage = Usd.Stage.Open(built["full"]["inset"]["usd"])
    with open(built["base"], encoding="utf-8") as f:
        base = json.load(f)
    entry = {"dirt": site["dirt"], "path_value": {**base["path_value"], **built["full"]["inset"]["path_value"]}}
    assert probe_site.dirt_slabs(entry) == {e["id"] + 1 for e in base["elements"] if e["role"] == "slab"}
    for on in (False, True):
        assert probe_site.set_dirt(stage, site["dirt"]["meshes"], on=on)
        for path, pair in site["dirt"]["meshes"].items():
            bound = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).ComputeBoundMaterial()[0]
            assert str(bound.GetPath()) == pair["on" if on else "off"], (on, path)
            assert U.class_label(stage.GetPrimAtPath(path)) == ["slab"]
