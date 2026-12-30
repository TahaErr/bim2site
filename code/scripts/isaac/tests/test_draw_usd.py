"""M2 Task 7: one scene draw as a USD stage over the base scene (draw_usd); M2 Task 13: its materials, lights and dome
texture over the M2 base scene."""
import collections
import copy
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re

import cv2
import numpy as np
import pytest
from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdShade

import draw_usd as D
import frame_ref
import labels as L
import look
import meshes
import parts
import paths as P
import scene_pkg as S
import scene_usd as U
import site_usd as SU
import states
from conftest import (DRAW_SEEDS, NEEDS_SCENE, draw_record, import_closure, needs_dataset, write_draw_package,
                      write_pbr_sets, write_texture_sets)

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "draw_digest.json")
# storey 0 erecting with share 0.5 and halfShare 0.5 over its two verticals (m = 1, h = 1): the column (rank 0) takes
# the half state erection_partial and the wall (rank 1) starter_bars, the state not yet advanced
FRONT = {"share": 0.5, "frontDir": 0, "frontSeed": 1, "halfShare": 0.5}
# the synthetic draws as (requested states, mixed settings), with conftest's DRAW_SEEDS. deck: the formwork of the
# column and the wall, the deck under slab 3 and round beam 4, and two props; erection: the column's panels, soldiers,
# ties and bar cage, and the wall's starter bars and kicker
SYNTHETIC_DRAWS = {"deck": (("formwork_deck", "empty"), ()), "erection": (("erection", "empty"), (FRONT, None))}
BOX_UV = {"panel": "merged", "kicker": "merged", "soldier": "instanced", "clamp": "instanced", "tie": "instanced"}
KIND_ORDER = ("panel", "soldier", "clamp", "tie", "bar", "kicker", "deck")     # a host's meshes, in this order
# the brief's materials of the part meshes: the white ones by their texture set, the coloured ones (the steel map times
# a palette colour) by their colour
PART_SETS = {"kicker": "concrete", "soldier": "timber", "tie": "rebar", "bar": "rebar"}
PART_COLOURS = {**{f"clamp_{k}": c for k, c in enumerate(look.CLAMP_COLORS)},
                **{f"outer_{k}": c for k, c in enumerate(look.PROP_COLORS)},
                "inner": look.PROP_INNER, "base": look.PROP_PLATE, "head": look.PROP_PLATE}
METALNESS = {"steel": 0.08, "rebar": 0.12}


@pytest.fixture
def pkg(tmp_path):
    """load_scene of write_draw_package(tmp_path / "pkg")."""
    return S.load_scene(write_draw_package(tmp_path / "pkg"))


@pytest.fixture
def textures(tmp_path):
    """The textures.json of write_texture_sets(tmp_path / "textures")."""
    return write_texture_sets(tmp_path / "textures")


@pytest.fixture
def pbr(tmp_path):
    """The pbr.json of write_pbr_sets(tmp_path / "pbr", full=True) (M3 Tasks 11 and 12: the realistic look of the base,
    the parts and the site)."""
    return write_pbr_sets(tmp_path / "pbr", full=True)


@pytest.fixture
def base(pkg, tmp_path, textures, pbr):
    """The path of the base manifest that scene_usd.write_scene_usd(pkg, tmp_path / "base", textures, pbr) writes."""
    U.write_scene_usd(pkg, str(tmp_path / "base"), textures, pbr)
    return str(tmp_path / "base" / "manifest.json")


def synthetic_draw(name, **over):
    """draw_record of the synthetic draw name (SYNTHETIC_DRAWS); over goes to draw_record (seeds, draw, frame)."""
    requested, mixed = SYNTHETIC_DRAWS[name]
    return draw_record(list(requested), mixed=list(mixed), **over)


def site_layer(pkg, base, record, folder) -> str:
    """The site.json of record's carryover site layer in folder (M3 Task 12), written when folder is missing."""
    if not os.path.exists(folder):
        eff = D._effective(pkg, record)
        SU.write_site(pkg, eff, parts.draw_parts(pkg, eff), record, str(folder), D.VARIANT_SETTINGS["carryover"],
                      base)
    return os.path.join(str(folder), SU.SITE_JSON)


def draw(pkg, base, record, out, flavour, look_value="browser"):
    """draw_usd.write_draw of record into out in flavour, over the carryover site layer written beside it
    (out + "_site")."""
    return D.write_draw(pkg, base, record, str(out), flavour, site_layer(pkg, base, record, str(out) + "_site"),
                        look_value)


def write(pkg, base, folder, name="deck", flavour="inset", **over):
    """draw of synthetic_draw(name, **over) into folder."""
    return draw(pkg, base, synthetic_draw(name, **over), folder, flavour)


def synthetic_manifests(folder) -> dict:
    """{"<name>/<flavour>": the draw manifest of the synthetic draw name in that flavour} for every draw of
    SYNTHETIC_DRAWS and both flavours, all written into folder: write_draw_package, the textures (write_texture_sets),
    the base scene (scene_usd.write_scene_usd) and the stages."""
    pkg = S.load_scene(write_draw_package(os.path.join(folder, "pkg")))
    U.write_scene_usd(pkg, os.path.join(folder, "base"), write_texture_sets(os.path.join(folder, "textures")),
                      write_pbr_sets(os.path.join(folder, "pbr"), full=True))
    base = os.path.join(folder, "base", "manifest.json")
    return {f"{name}/{flavour}": D.write_draw(pkg, base, synthetic_draw(name), os.path.join(folder, name, flavour),
                                              flavour, site_layer(pkg, base, synthetic_draw(name),
                                                                  os.path.join(folder, name, "site")), "browser")
            for name in SYNTHETIC_DRAWS for flavour in D.FLAVOURS}


def synthetic_digests(folder) -> dict:
    """{"<name>/<flavour>": the digest of the synthetic draw name in that flavour} of synthetic_manifests(folder).
    tests/data/draw_digest.json holds what this gave when Task 7 wrote it."""
    return {key: man["digest"] for key, man in synthetic_manifests(folder).items()}


def bound(stage, prim) -> str:
    """The path of the material bound to prim (a prim of stage, or its path)."""
    prim = stage.GetPrimAtPath(prim) if isinstance(prim, str) else prim
    return str(UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0].GetPath())


def expected_material(name, kind, host, plywood) -> tuple:
    """(the material path, its texture set, its linear colour multiplier) that the brief gives the part mesh named name
    of kind with host under the plywood seed: film or raw by look.plywood_film for a panel or deck, the steel map times
    a palette colour for a clamp or prop mesh (the stage's own material LOOKS/steel_<name>), and the base scene's
    material of the kicker's, soldier's, tie's or bar's texture set."""
    white = (1.0, 1.0, 1.0)
    if kind in ("panel", "deck"):
        chosen = "film" if look.plywood_film(plywood, host) else "raw"
        return f"/World/Looks/{chosen}", chosen, white
    if name in PART_COLOURS:
        return f"/World/Looks/steel_{name}", "steel", look.hex_linear(PART_COLOURS[name])
    return f"/World/Looks/{PART_SETS[name]}", PART_SETS[name], white


def lights(stage) -> list:
    """The paths of the prims of stage that are lights (UsdLux.LightAPI or a type named ...Light), in traversal
    order."""
    return [str(p.GetPath()) for p in stage.TraverseAll()
            if p.HasAPI(UsdLux.LightAPI) or "Light" in p.GetTypeName()]


def authored(prim) -> dict:
    """{name: value} of prim's authored attributes."""
    return {attr.GetName(): attr.Get() for attr in prim.GetAuthoredAttributes()}


def sha_of(path) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def effective(pkg, record) -> states.Effective:
    """The draw's states as the brief derives them from a frame record: effective_for_draw with the storey records'
    mixed settings, len(storeys) storeys, scene_draw's requested states and its geometry seed."""
    draw = record["scene_draw"]
    return states.effective_for_draw(pkg.elements, len(record["storeys"]), draw["requested"],
                                     [s["mixed"] for s in record["storeys"]], draw["seeds"]["geometry"])


def points(stage, path) -> np.ndarray:
    """The float32 points of the prim at path."""
    return np.array(stage.GetPrimAtPath(path).GetAttribute("points").Get(), dtype=np.float32)


def part_prims(stage) -> list:
    """The prims under /World/Parts that carry a class label, in traversal order."""
    return [p for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Parts")) if U.class_label(p)]


def posix(path) -> str:
    """The absolute path with forward slashes, as the draw manifest and the sublayer name files."""
    return os.path.abspath(path).replace("\\", "/")


def local(rows, box) -> np.ndarray:
    """rows (n, 3) in the frame of box: (along its u, across it, up) about its centre."""
    c, s = math.cos(box.yaw), math.sin(box.yaw)
    dx, dy, dz = (rows.astype(float) - (box.cx, box.cy, box.cz)).T
    return np.stack([dx * c + dy * s, -dx * s + dy * c, dz], axis=1)


def expected_meshes(pkg, record, flavour) -> dict:
    """{part prim path: Mesh} of the draw by the brief's rules, in the stage's order: the hosts in id order, each with
    its meshes in KIND_ORDER (the clamps by colour index), then the props in order with outer_{k}, inner, base and head.
    Boxes use BOX_UV, deck boxes "merged" and prop plates "instanced"; bars and prop tubes are cylinders; each kind's
    records are merged in their order; the inset flavour's panels are 2 x PANEL_INSET_M smaller in each size."""
    d = parts.draw_parts(pkg, effective(pkg, record))
    cut = 2 * L.PANEL_INSET_M if flavour == "inset" else 0.0
    hosts = collections.defaultdict(dict)          # host: {(kind position, colour index): (name, meshes)}
    for host, vp in d.vertical.items():
        colours = iter(d.clamp_colour[host])
        for b in vp.boxes:
            k = next(colours) if b.part == "clamp" else 0
            c = cut if b.part == "panel" else 0.0
            name = f"clamp_{k}" if b.part == "clamp" else b.part
            hosts[host].setdefault((KIND_ORDER.index(b.part), k), (name, []))[1].append(
                meshes.box_mesh(b.cx, b.cy, b.cz, b.sx - c, b.sy - c, b.sz - c, b.yaw, BOX_UV[b.part]))
        for r in vp.bars:
            hosts[host].setdefault((KIND_ORDER.index("bar"), 0), ("bar", []))[1].append(
                meshes.bar_mesh(r.x, r.y, r.z0, r.z1, r.size))
    for host, items in d.deck.items():
        hosts[host][(KIND_ORDER.index("deck"), 0)] = ("deck", [
            meshes.plate_mesh(i.ring, i.holes, i.z0, i.z1) if isinstance(i, parts.Plate)
            else meshes.box_mesh(i.cx, i.cy, i.cz, i.sx, i.sy, i.sz, i.yaw, "merged") for i in items])
    out = {}
    for host in sorted(hosts):
        for _, (name, group) in sorted(hosts[host].items()):
            out[f"/World/Parts/E{host:04d}/{name}"] = meshes.merge(group)
    for p, k in zip(d.props, d.prop_colour, strict=True):
        for part in parts.prop_parts(p):
            out[f"/World/Parts/Prop_{p.i:04d}/{f'outer_{k}' if part.kind == 'outer' else part.kind}"] = (
                meshes.bar_mesh(part.x, part.y, part.z0, part.z1, part.size) if part.shape == "cyl" else
                meshes.box_mesh(part.x, part.y, (part.z0 + part.z1) / 2, part.size, part.size, part.z1 - part.z0, 0.0,
                                "instanced"))
    return out


def test_stage_composes(pkg, base, tmp_path):
    # the deck draw (storey 0 formwork_deck) in the inset flavour: usd-core opens stage.usdc over the base, the column
    # in formwork computes as invisible, the floor slab stands, and the column's panel Mesh carries its class and host
    man = write(pkg, base, tmp_path / "deck")
    stage = Usd.Stage.Open(man["usd"])                 # held: a prim of a released stage is invalid
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0 and UsdGeom.GetStageUpAxis(stage) == "Z"
    assert str(stage.GetDefaultPrim().GetPath()) == "/World"
    with open(base, encoding="utf-8") as f:
        assert list(stage.GetRootLayer().subLayerPaths) == [man["site"]["usd"], posix(json.load(f)["usd"])]
    column = stage.GetPrimAtPath("/World/Building/Storey_0/E0001")
    assert column.GetTypeName() == "Mesh" and UsdGeom.Imageable(column).ComputeVisibility() == "invisible"
    floor = stage.GetPrimAtPath("/World/Building/Storey_0/E0000")
    assert floor.GetTypeName() == "Mesh" and UsdGeom.Imageable(floor).ComputeVisibility() == "inherited"
    panel = stage.GetPrimAtPath("/World/Parts/E0001/panel")
    assert panel.GetTypeName() == "Mesh" and UsdGeom.Imageable(panel).ComputeVisibility() == "inherited"
    assert U.class_label(panel) == ["panel"] and panel.GetAttribute("cmp:host").Get() == 1
    assert man["hidden"] == [1, 2, 3, 4]               # both verticals in formwork; storey 1's slab and beam not cast

def test_draw_manifest_path_value(pkg, base, tmp_path):
    # every labelled part prim has a value, its host's id + 1, and nothing else has one; the column's panel and bar
    # prims share its value; the props have the values len(elements) + 1 + i in order (935 + i in the real scene)
    n = len(pkg.elements)
    found = {}
    for name in SYNTHETIC_DRAWS:
        man = found[name] = write(pkg, base, tmp_path / name, name)
        stage = Usd.Stage.Open(man["usd"])
        prims = part_prims(stage)
        assert prims and list(man["path_value"]) == [str(p.GetPath()) for p in prims]
        assert list(man["path_value"].values()) == [p.GetAttribute("cmp:host").Get() + 1 for p in prims]
        assert all(type(v) is int for v in man["path_value"].values())
    cage = found["erection"]["path_value"]             # the column in erection_partial: panels and a bar cage
    assert cage["/World/Parts/E0001/panel"] == cage["/World/Parts/E0001/bar"] == 2
    deck = found["deck"]
    assert [(p["i"], p["id"]) for p in deck["props"]] == [(0, n), (1, n + 1)]
    for p in deck["props"]:
        values = [v for path, v in deck["path_value"].items() if path.startswith(f"/World/Parts/Prop_{p['i']:04d}/")]
        assert values == [n + 1 + p["i"]] * 4
    # the deck plywood carries the values of the slab and the beam that it stands for, which are hidden in this draw
    assert (deck["path_value"]["/World/Parts/E0003/deck"], deck["path_value"]["/World/Parts/E0004/deck"]) == (4, 5)

def test_inset_panels(pkg, base, tmp_path):
    # the same draw in both flavours: the same prims; each inset panel box lies 0.5 mm inside the flat one on every
    # face, about the record's centre, and the flat one has the record's sizes; every other part is equal
    record = synthetic_draw("deck")
    inset = draw(pkg, base, record, str(tmp_path / "inset"), "inset")
    flat = draw(pkg, base, record, str(tmp_path / "flat"), "flat")
    si, sf = Usd.Stage.Open(inset["usd"]), Usd.Stage.Open(flat["usd"])
    assert list(inset["path_value"]) == list(flat["path_value"]) and inset["counts"] == flat["counts"]
    d = parts.draw_parts(pkg, effective(pkg, record))
    panels = 0
    for path in inset["path_value"]:
        a, b = points(si, path), points(sf, path)
        if not path.endswith("/panel"):
            assert np.array_equal(a, b), path
            continue
        boxes = [x for x in d.vertical[int(path.split("/")[3][1:])].boxes if x.part == "panel"]
        assert len(a) == len(b) == 36 * len(boxes)
        for j, box in enumerate(boxes):
            li, lf = local(a[36 * j:36 * j + 36], box), local(b[36 * j:36 * j + 36], box)
            assert np.array_equal(np.sign(li), np.sign(lf))
            assert np.allclose(np.abs(lf), (box.sx / 2, box.sy / 2, box.sz / 2), rtol=0, atol=2e-6), path
            assert np.allclose(np.abs(lf) - np.abs(li), L.PANEL_INSET_M, rtol=0, atol=2e-6), path
            panels += 1
    assert panels == 8                                 # four panels each on the column and the wall

def test_stage_parts_follow_the_draw(pkg, base, tmp_path):
    # two draws that differ only in seeds.geometry: different panel points, and only the column's and the wall's parts
    # differ (the deck and the props are seed-free); the same draw written twice gives the same digest, and so does a
    # draw that differs only in seeds.plywood, which moves no part
    first = write(pkg, base, tmp_path / "first")
    other = write(pkg, base, tmp_path / "other", seeds={**DRAW_SEEDS, "geometry": 7})
    assert first["scene_draw"]["seeds"]["geometry"] == 20261129 and other["scene_draw"]["seeds"]["geometry"] == 7
    a, b = Usd.Stage.Open(first["usd"]), Usd.Stage.Open(other["usd"])
    for host in (1, 2):
        pa, pb = points(a, f"/World/Parts/E{host:04d}/panel"), points(b, f"/World/Parts/E{host:04d}/panel")
        assert pa.shape != pb.shape or not np.array_equal(pa, pb)
    same = {path for path, entry in first["digest"].items() if other["digest"].get(path) == entry}
    assert same == {path for path in first["digest"] if re.match(r"/World/Parts/(E0003|E0004|Prop_\d{4})/", path)}
    again = write(pkg, base, tmp_path / "again")
    assert again["digest"] == first["digest"] and again["digest_sha256"] == first["digest_sha256"]
    plywood = write(pkg, base, tmp_path / "plywood", seeds={**DRAW_SEEDS, "plywood": 99})
    assert plywood["digest"] == first["digest"]

def test_refuses_existing(pkg, base, tmp_path):
    # an existing out_dir stops write_draw with the rename instruction, before anything is read or written, whatever it
    # holds
    folder = tmp_path / "deck"
    folder.mkdir()
    (folder / "stage.usdc").write_bytes(b"old")
    with pytest.raises(FileExistsError) as err:
        write(pkg, base, folder)
    assert str(err.value) == P.rename_text(str(folder))
    assert os.listdir(folder) == ["stage.usdc"] and (folder / "stage.usdc").read_bytes() == b"old"
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileExistsError):
        write(pkg, base, empty)
    assert os.listdir(empty) == []

def test_digest_fixture(tmp_path):
    # the synthetic draws' digests in both flavours equal tests/data/draw_digest.json, which holds every kind of part
    # prim: the six host meshes, the deck and the four prop meshes
    with open(FIXTURE, encoding="utf-8") as f:
        expected = json.load(f)
    assert list(expected) == ["deck/inset", "deck/flat", "erection/inset", "erection/flat"]
    names = {path.rsplit("/", 1)[1].split("_")[0] for digest in expected.values() for path in digest}
    assert names == {"panel", "soldier", "clamp", "tie", "bar", "kicker", "deck", "outer", "inner", "base", "head"}
    assert synthetic_digests(str(tmp_path)) == expected

@NEEDS_SCENE
@needs_dataset("gercekci-v2")
def test_real_formwork_deck_draw(tmp_path, textures, pbr):
    # draw c052_d09 of gercekci-v2 (its first record, read through frame_ref.select_draws) over a base scene of the real
    # package (M2 Task 13: written here with the synthetic textures): panel, formwork and prop prims exist, and the
    # props equal parts.prop_layout's on the draw's formwork_deck storey, with the values 935 + i
    pkg = S.load_scene(os.path.join(P.SCENES_DIR, P.SCENE_ID))
    records = frame_ref.select_draws(os.path.join(P.DATASETS_DIR, "gercekci-v2"), ["c052_d09"])
    U.write_scene_usd(pkg, str(tmp_path / "base"), textures, pbr)
    base = str(tmp_path / "base" / "manifest.json")
    man = draw(pkg, base, records[0], str(tmp_path / "c052_d09"), "inset")
    stage = Usd.Stage.Open(man["usd"])
    classes = collections.Counter(U.class_label(p)[0] for p in part_prims(stage))
    assert classes["panel"] > 0 and classes["formwork"] > 0 and classes["prop"] > 0
    assert dict(classes) == man["counts"]["by_class"]
    shoring = [k for k, state in enumerate(effective(pkg, records[0]).state) if state in states.SHORING_STATES]
    props = parts.prop_layout(pkg, shoring[0], len(pkg.elements))
    assert len(shoring) == 1 and props and man["props"] == [p._asdict() for p in props]
    values = [man["path_value"][f"/World/Parts/Prop_{p.i:04d}/inner"] for p in props]
    assert values == [935 + i for i in range(len(props))]


def test_part_materials(pkg, base, tmp_path, textures):
    # M2 Task 13: panels and deck bind film or raw by look.plywood_film(seeds.plywood, host id); clamp_k binds the steel
    # map times CLAMP_COLORS[k], the prop meshes the steel map times their colours, kickers concrete, soldiers timber,
    # and ties and bars rebar. The plywood seeds 1 and 3 give hosts 1 and 3 film under one and raw under the other. The
    # coloured materials are the stage's own (its root layer defines them) and carry no label; the white ones are the
    # base scene's. Both flavours alike
    folder = os.path.dirname(textures)
    film = collections.defaultdict(set)              # host: the plywood draws seen
    clamps, props = set(), set()
    for plywood in (1, 3):
        for name in SYNTHETIC_DRAWS:
            for flavour in D.FLAVOURS:
                record = synthetic_draw(name, seeds={**DRAW_SEEDS, "plywood": plywood})
                man = draw(pkg, base, record, str(tmp_path / f"{plywood}" / name / flavour), flavour)
                stage = Usd.Stage.Open(man["usd"])
                layer = stage.GetRootLayer()
                for prim in part_prims(stage):
                    kind, host = prim.GetAttribute("cmp:kind").Get(), prim.GetAttribute("cmp:host").Get()
                    path, texture_set, colour = expected_material(prim.GetName(), kind, host, plywood)
                    assert bound(stage, prim) == path, prim.GetPath()
                    colour_map = UsdShade.Shader(stage.GetPrimAtPath(f"{path}/Colour"))
                    assert colour_map.GetInput("file").Get().path == posix(os.path.join(folder,
                                                                                         f"{texture_set}_map.png"))
                    assert tuple(colour_map.GetInput("scale").Get()) == pytest.approx((*colour, 1.0), rel=1e-6)
                    surface = UsdShade.Shader(stage.GetPrimAtPath(f"{path}/Surface"))
                    assert surface.GetInput("metallic").Get() == pytest.approx(METALNESS.get(texture_set, 0.0))
                    # M3 Task 12: a coloured material lies in the browser variant of the stage's root layer
                    inside = layer.GetPrimAtPath(path.replace("/World/Looks/", "/World/Looks{look=browser}", 1))
                    assert layer.GetPrimAtPath(path) is None and (inside is not None) == (colour != (1.0, 1.0, 1.0))
                    if kind in ("panel", "deck"):
                        film[host].add(path.endswith("/film"))
                    elif kind == "clamp":
                        clamps.add(prim.GetName())
                    elif kind == "prop":
                        props.add(prim.GetName())
                for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Looks")):
                    assert U.class_label(prim) == [] and not any(
                        schema.startswith("SemanticsLabelsAPI") for schema in prim.GetAppliedSchemas())
    assert film[1] == film[3] == {True, False} and set(film) == {1, 2, 3, 4}
    assert clamps == {f"clamp_{k}" for k in range(5)}                  # every clamp colour, every prop mesh
    assert props == {"outer_1", "inner", "base", "head"}               # both props draw PROP_COLORS[1]


def test_stage_lights(pkg, base, tmp_path):
    # M2 Task 13: the inset stage holds look.author_lights' two lights for the draw's sun with the dome.hdr beside the
    # stage, as author_lights writes them on a stage of their own; the flat stage holds no light, in its layer or in
    # the base, and no dome.hdr
    record = synthetic_draw("deck")
    el, az = record["scene_draw"]["sun_elevation"], record["scene_draw"]["sun_azimuth"]
    inset = draw(pkg, base, record, str(tmp_path / "inset"), "inset")
    flat = draw(pkg, base, record, str(tmp_path / "flat"), "flat")
    dome = posix(tmp_path / "inset" / "dome.hdr")
    stage = Usd.Stage.Open(inset["usd"])
    assert lights(stage) == [look.SUN_PATH, look.SKY_PATH]
    ref = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(ref, "/World")
    look.author_lights(ref, el, az, dome)
    for path in (look.LIGHTS_PATH, look.SUN_PATH, look.SKY_PATH):
        prim, want = stage.GetPrimAtPath(path), ref.GetPrimAtPath(path)
        assert (prim.GetTypeName(), prim.GetAppliedSchemas()) == (want.GetTypeName(), want.GetAppliedSchemas())
        assert authored(prim) == authored(want), path
    assert stage.GetPrimAtPath(look.SKY_PATH).GetAttribute("inputs:texture:file").Get().path == dome
    assert (el, az) == (45.0, 120.0)                                             # conftest.meta's sun
    assert tuple(stage.GetPrimAtPath(look.SUN_PATH).GetAttribute("xformOp:rotateXYZ").Get()) == (45.0, 0.0, 120.0)
    assert sorted(os.listdir(tmp_path / "inset")) == ["dome.hdr", "manifest.json", "stage.usdc"]
    flat_stage = Usd.Stage.Open(flat["usd"])
    assert lights(flat_stage) == [] and not flat_stage.GetPrimAtPath(look.LIGHTS_PATH)
    assert sorted(os.listdir(tmp_path / "flat")) == ["manifest.json", "stage.usdc"] and flat["dome"] is None


def test_dome_file_channels(pkg, base, tmp_path):
    # M2 Task 13: dome.hdr beside the inset stage, read back with cv2.imread and turned from BGR to RGB, equals
    # look.dome_texture of the draw's sun within the precision of Radiance's RGBE (a shared exponent and 8-bit
    # mantissas: each channel within 2 ** -7 of its pixel's largest channel); on the row nearest the zenith, row 0, blue
    # exceeds red, as in the sky; the manifest names the file with its sha256. A draw with another sun gets its own
    found = {}
    for el in (45.0, 20.0):                                  # conftest.meta's sun, then a lower one
        record = synthetic_draw("deck")
        record["scene_draw"]["sun_elevation"] = el
        man = draw(pkg, base, record, str(tmp_path / f"{el:g}"), "inset")
        path = tmp_path / f"{el:g}" / "dome.hdr"
        assert man["dome"] == {"path": posix(path), "sha256": sha_of(path)}
        rgb = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
        want = look.dome_texture(el, 120.0)
        assert rgb.dtype == np.float32 and rgb.shape == want.shape == (512, 1024, 3)
        assert np.all(np.abs(rgb - want) <= want.max(axis=-1, keepdims=True) * 2.0 ** -7), el
        assert np.all(rgb[0, :, 2] > rgb[0, :, 0]), el
        found[el] = man["dome"]["sha256"]
    assert found[45.0] != found[20.0]


def test_base_is_m2(pkg, base, tmp_path, textures):
    # M2 Task 13: each stage sublayers the M2 base's scene.usdc (inset) or scene_flat.usdc (flat), and its manifest's
    # base entry holds the sha256 of that base manifest and USD file, and the base's textures.json. A base manifest
    # of M1's form (no code hashes, no textures.json), one whose code is not today's, and one whose textures.json
    # changed after the base was written stop write_draw with ValueError before anything is written
    with open(base, "rb") as f:
        raw = f.read()
    content = json.loads(raw)
    for flavour, key in (("inset", "usd"), ("flat", "usd_flat")):
        man = draw(pkg, base, synthetic_draw("deck"), str(tmp_path / flavour), flavour)
        stage = Usd.Stage.Open(man["usd"])
        # M3 Task 12: the site layer, then the base
        assert list(stage.GetRootLayer().subLayerPaths) == [man["site"]["usd"], posix(content[key])]
        assert man["base"] == {"manifest": posix(base), "manifest_sha256": hashlib.sha256(raw).hexdigest(),
                               "usd": posix(content[key]), "usd_sha256": content[f"{key}_sha256"]}
        assert sha_of(content[key]) == content[f"{key}_sha256"] and man["textures"] == content["textures"]

    def variant(name, content_) -> str:
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(content_), encoding="utf-8")
        return str(path)

    m1 = {k: v for k, v in content.items() if k not in ("code", "textures", "calibration", "versions")}
    m2 = {k: v for k, v in content.items() if k != "pbr"}                   # M3 Task 12: a base without pbr.json
    other_code = dict(content, code=dict(content["code"], **{"look.py": "0" * 16}))
    site = site_layer(pkg, base, synthetic_draw("deck"), tmp_path / "inset_site")
    cases = [variant("m1", m1), variant("m2", m2), variant("other_code", other_code)]
    for manifest in cases:
        with pytest.raises(ValueError):
            D.write_draw(pkg, manifest, synthetic_draw("deck"), str(tmp_path / "out"), "inset", site, "browser")
        assert not os.path.exists(tmp_path / "out"), manifest
    with open(textures, "ab") as f:                       # textures.json changed after the base was written
        f.write(b"\n")
    with pytest.raises(ValueError, match="textures.json"):
        D.write_draw(pkg, base, synthetic_draw("deck"), str(tmp_path / "out"), "inset", site, "browser")
    assert not os.path.exists(tmp_path / "out")


def test_geometry_unchanged(tmp_path):
    # M2 Task 13: the materials, the lights and the dome leave Task 7's geometry, labels and values: the synthetic
    # draws' digests in both flavours, taken from stages that carry the look (every part prim bound to a textured
    # material, the lights in the inset stages only), still equal tests/data/draw_digest.json
    with open(FIXTURE, encoding="utf-8") as f:
        expected = json.load(f)
    found = synthetic_manifests(str(tmp_path))
    assert list(found) == list(expected)
    for key, man in found.items():
        assert man["digest"] == expected[key] and D.digest(man["usd"]) == expected[key], key
        stage = Usd.Stage.Open(man["usd"])
        for prim in part_prims(stage):
            texture = UsdShade.Shader(stage.GetPrimAtPath(f"{bound(stage, prim)}/Colour"))
            assert texture.GetIdAttr().Get() == "UsdUVTexture", prim.GetPath()
        assert lights(stage) == ([look.SUN_PATH, look.SKY_PATH] if key.endswith("/inset") else []), key


# Beyond the brief's list: the meshes against the records, the Mesh attributes and order, an all-concrete draw, the
# manifest record, the code hashes against the imports, the refusals of write_draw, and main.

def test_part_meshes_follow_the_records(pkg, base, tmp_path):
    # every part prim of both synthetic draws in both flavours holds, in the stage's order, the points, normals and st
    # of expected_meshes, the meshes of the draw's records by the brief's rules
    for name in SYNTHETIC_DRAWS:
        record = synthetic_draw(name)
        for flavour in D.FLAVOURS:
            man = draw(pkg, base, record, str(tmp_path / name / flavour), flavour)
            stage = Usd.Stage.Open(man["usd"])
            want = expected_meshes(pkg, record, flavour)
            got = part_prims(stage)
            assert [str(p.GetPath()) for p in got] == list(want)
            for prim in got:
                mesh, ref = UsdGeom.Mesh(prim), want[str(prim.GetPath())]
                st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st").Get()
                assert np.array_equal(np.array(mesh.GetPointsAttr().Get()), ref.points), prim.GetPath()
                assert np.array_equal(np.array(mesh.GetNormalsAttr().Get()), ref.normals), prim.GetPath()
                assert np.array_equal(np.array(st), ref.st), prim.GetPath()

def test_part_mesh_attributes(pkg, base, tmp_path):
    # /World/Parts holds an Xform per host in id order and per prop; each part Mesh has non-indexed triangles,
    # faceVarying normals and st, its extent, doubleSided, subdivisionScheme none, rightHanded, the class label of its
    # kind, cmp:host (Int) and cmp:kind (Token), and is bound to a material under /World/Looks (test_part_materials
    # gives which)
    man = write(pkg, base, tmp_path / "deck")
    stage = Usd.Stage.Open(man["usd"])
    t = Sdf.ValueTypeNames
    root = stage.GetPrimAtPath("/World/Parts")
    assert root.GetTypeName() == "Xform" and [(p.GetName(), p.GetTypeName()) for p in root.GetChildren()] == [
        ("E0001", "Xform"), ("E0002", "Xform"), ("E0003", "Xform"), ("E0004", "Xform"), ("Prop_0000", "Xform"),
        ("Prop_0001", "Xform")]
    assert [p.GetName() for p in root.GetChild("E0001").GetChildren()] == [
        "panel", "soldier", "clamp_0", "clamp_1", "clamp_2", "clamp_3", "clamp_4"]
    assert [p.GetName() for p in root.GetChild("Prop_0001").GetChildren()] == ["outer_1", "inner", "base", "head"]
    for prim in part_prims(stage):
        mesh = UsdGeom.Mesh(prim)
        pts = np.array(mesh.GetPointsAttr().Get())
        n = len(pts)
        assert n and list(mesh.GetFaceVertexCountsAttr().Get()) == [3] * (n // 3) and n % 3 == 0
        assert list(mesh.GetFaceVertexIndicesAttr().Get()) == list(range(n))
        assert mesh.GetNormalsInterpolation() == "faceVarying" and len(mesh.GetNormalsAttr().Get()) == n
        st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        assert st.GetInterpolation() == "faceVarying" and st.GetTypeName() == t.TexCoord2fArray and len(st.Get()) == n
        assert np.array_equal(np.array(mesh.GetExtentAttr().Get()), [pts.min(axis=0), pts.max(axis=0)])
        assert mesh.GetDoubleSidedAttr().Get() is True and mesh.GetSubdivisionSchemeAttr().Get() == "none"
        assert mesh.GetOrientationAttr().Get() == "rightHanded"
        kind = prim.GetAttribute("cmp:kind").Get()
        assert kind == ("prop" if prim.GetParent().GetName().startswith("Prop_") else prim.GetName().split("_")[0])
        assert U.class_label(prim) == [L.PART_CLASS[kind]]
        assert prim.GetAttribute("cmp:kind").GetTypeName() == t.Token
        assert prim.GetAttribute("cmp:host").GetTypeName() == t.Int
        assert bound(stage, prim).startswith("/World/Looks/")

def test_an_all_concrete_draw_has_no_parts(pkg, base, tmp_path):
    # every storey concrete: every body stands, nothing is hidden, and /World/Parts is an empty Xform
    man = draw(pkg, base, draw_record(["concrete", "concrete"]), str(tmp_path / "concrete"), "flat")
    assert (man["hidden"], man["path_value"], man["props"], man["digest"]) == ([], {}, [], {})
    assert man["counts"] == {"by_class": {}, "prims": 0}
    stage = Usd.Stage.Open(man["usd"])
    root = stage.GetPrimAtPath("/World/Parts")
    assert root.GetTypeName() == "Xform" and root.GetChildren() == []
    bodies = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    assert len(bodies) == 6 and all(UsdGeom.Imageable(p).ComputeVisibility() == "inherited" for p in bodies)

def test_manifest_record(pkg, base, tmp_path):
    # the folder holds stage.usdc and manifest.json, whose content is the returned record with the brief's keys in its
    # order: the base entry (the flat flavour's base USD), the stage's sha256, the draw's states, the hidden bodies, the
    # counts by class in class code order, the digest of the stage, textures.json, the dome texture (none in the flat
    # flavour), the calibration, the code hashes and the versions (M2 Task 13: textures, dome, calibration and cv2)
    record = synthetic_draw("erection")
    folder = tmp_path / "erection"
    man = draw(pkg, base, record, str(folder), "flat")
    assert sorted(os.listdir(folder)) == ["manifest.json", "stage.usdc"]
    with open(folder / "manifest.json", encoding="utf-8") as f:
        assert json.load(f) == man
    assert list(man) == ["dataset", "draw", "flavour", "look", "base", "site", "usd", "usd_sha256", "scene_draw",
                         "effective", "hidden", "deck_hosts", "counts", "path_value", "props", "digest",
                         "digest_sha256", "textures", "dome", "calibration", "code", "versions"]       # M3 Task 12
    with open(base, "rb") as f:
        raw = f.read()
    assert man["textures"] == json.loads(raw)["textures"] and man["dome"] is None
    assert man["calibration"] == json.loads(raw)["calibration"] == look.calibration_record()
    flat = json.loads(raw)["usd_flat"]
    with open(flat, "rb") as f:
        flat_sha = hashlib.sha256(f.read()).hexdigest()
    assert man["base"] == {"manifest": posix(base), "manifest_sha256": hashlib.sha256(raw).hexdigest(),
                           "usd": posix(flat), "usd_sha256": flat_sha}
    assert (man["dataset"], man["draw"], man["flavour"], man["usd"]) == ("ds", "c900_d00", "flat",
                                                                         posix(folder / "stage.usdc"))
    with open(folder / "stage.usdc", "rb") as f:
        assert man["usd_sha256"] == hashlib.sha256(f.read()).hexdigest()
    assert man["scene_draw"] == record["scene_draw"] and man["props"] == []
    assert man["effective"] == {"state": ["erection", "empty"], "slab_above": [False, False], "floor": [True, False]}
    assert man["hidden"] == [1, 2, 3, 4]
    assert man["counts"] == {"by_class": {"panel": 1, "formwork": 1, "rebar": 3, "kicker": 1}, "prims": 6}
    assert list(man["counts"]["by_class"]) == ["panel", "formwork", "rebar", "kicker"]
    stage = Usd.Stage.Open(man["usd"])
    kicker = np.ascontiguousarray(points(stage, "/World/Parts/E0002/kicker"), dtype="<f4")
    assert man["digest"]["/World/Parts/E0002/kicker"] == {
        "points_sha256": hashlib.sha256(kicker.tobytes()).hexdigest(), "class": "kicker", "host": 2, "value": 3}
    parts_paths = [path for path in man["path_value"] if path.startswith(D.PARTS_PATH)]
    assert list(man["digest"]) == sorted(parts_paths) and man["digest"] == D.digest(man["usd"])
    with open(man["site"]["manifest"], encoding="utf-8") as f:                # M3 Task 12: the site's values
        site = json.load(f)
    assert {k: v for k, v in man["path_value"].items() if not k.startswith(D.PARTS_PATH)} == site["path_value"]
    assert man["look"] == "browser" and man["deck_hosts"] == {}
    assert man["digest_sha256"] == hashlib.sha256(P.json_bytes(man["digest"])).hexdigest()
    assert man["code"] == P.code_hashes(*D.CODE_FILES)
    assert man["versions"] == {"python": platform.python_version(), "numpy": np.__version__, "cv2": cv2.__version__,
                               "usd-core": importlib.metadata.version("usd-core")}

def test_code_files_cover_the_imports():
    # CODE_FILES is draw_usd.py and every scripts/isaac module that it imports, directly or through another module
    # (M2 Task 13: look.py among them, besides jsnum.py, scene_usd.py and inset.py)
    closure = import_closure("draw_usd.py")
    assert len(D.CODE_FILES) == len(set(D.CODE_FILES)) and set(D.CODE_FILES) == closure == {
        "draw_usd.py", "states.py", "parts.py", "meshes.py", "jsnum.py", "labels.py", "scene_pkg.py", "scene_usd.py",
        "inset.py", "paths.py", "look.py", "site_usd.py", "clutter.py", "figures.py", "pbr.py", "shapes.py",
        "site_extra.py", "site_models.py"}                                     # M3 Task 12: the site layer's modules

def test_write_draw_refusals_write_nothing(pkg, base, tmp_path):
    # another flavour, a base manifest of another scene package, a base USD that is not the one its manifest hashes,
    # storey records that are not the port's states and a record with another number of storeys: ValueError, and
    # nothing is made
    with open(base, encoding="utf-8") as f:
        good = json.load(f)

    def variant(name, **over) -> str:
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({**good, **over}), encoding="utf-8")
        return str(path)

    record = synthetic_draw("deck")
    site = site_layer(pkg, base, record, tmp_path / "site")
    other_state = copy.deepcopy(record)
    other_state["storeys"][0]["state"] = "formwork_cast"
    one_storey = copy.deepcopy(record)
    del one_storey["storeys"][1]
    out = tmp_path / "out"
    cases = [(base, record, "both"),
             (variant("other_scene", scene_sha256={"scene.json": "0" * 64, "geometry.bin": "0" * 64}), record, "inset"),
             (variant("other_usd", usd_sha256="0" * 64), record, "inset"),
             (variant("other_flat", usd_flat_sha256="0" * 64), record, "flat"),
             (base, other_state, "inset"), (base, one_storey, "inset")]
    for manifest, rec, flavour in cases:
        with pytest.raises(ValueError):
            D.write_draw(pkg, manifest, rec, str(out), flavour, site, "browser")
        assert not os.path.exists(out), (manifest, flavour)
    with pytest.raises(ValueError):                       # M3 Task 12: a look that is none of scene_usd.LOOKS
        D.write_draw(pkg, base, record, str(out), "inset", site, "measured")
    other_draw = site_layer(pkg, base, synthetic_draw("erection", draw=1), tmp_path / "other_site")
    with pytest.raises(ValueError, match="site layer"):   # the site layer of another draw
        D.write_draw(pkg, base, record, str(out), "inset", other_draw, "browser")
    assert not os.path.exists(out)

def test_a_readable_out_dir_that_is_not_writable_gets_nothing(tmp_path, monkeypatch):
    # an out_dir that the read guard accepts and the write guard refuses (a scene package's place) gets nothing
    monkeypatch.setattr(P, "SCENES_DIR", str(tmp_path / "scenes"))
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "isaac"))
    monkeypatch.setattr(P, "_PYTEST_ROOT", str(tmp_path / "elsewhere"))     # tmp_path is no longer a place to write
    pkg = S.load_scene(write_draw_package(tmp_path / "isaac" / "pkg"))
    U.write_scene_usd(pkg, str(tmp_path / "isaac" / "base"), write_texture_sets(tmp_path / "isaac" / "textures"),
                      write_pbr_sets(tmp_path / "isaac" / "pbr", full=True))
    out = tmp_path / "scenes" / P.SCENE_ID / "draw"
    assert P.check_allowed(str(out / "stage.usdc"))
    with pytest.raises(PermissionError):
        write(pkg, str(tmp_path / "isaac" / "base" / "manifest.json"), out)
    assert not os.path.exists(tmp_path / "scenes")


def main_places(tmp_path, monkeypatch, frames=None) -> str:
    """Point paths.SCENES_DIR, OUT_DIR and ISX_OUT at tmp_path; write write_draw_package there as the base scene
    package, the textures at ISX_OUT/m2/textures, the base scene USD at ISX_OUT/m3/scene/<scene>, and
    OUT_DIR/m3/ds/frames.json holding frames (by default two records of each synthetic draw: the deck as c900_d00 and
    the erection as c900_d01). Returns the stages folder ISX_OUT/m3/carryover/stages/ds as draw_usd names it."""
    monkeypatch.setattr(P, "SCENES_DIR", str(tmp_path / "scenes"))
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "isaac"))
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    pkg = S.load_scene(write_draw_package(tmp_path / "scenes" / P.SCENE_ID))
    os.makedirs(tmp_path / "isx" / "m3")
    U.write_scene_usd(pkg, str(tmp_path / "isx" / "m3" / "scene" / P.SCENE_ID),
                      write_texture_sets(tmp_path / "isx" / "m2" / "textures"),
                      write_pbr_sets(tmp_path / "isx" / "m3" / "pbr", full=True))
    if frames is None:
        frames = [synthetic_draw(name, draw=d, frame=5 * d + j)
                  for d, name in enumerate(SYNTHETIC_DRAWS) for j in (0, 1)]
    listing = {"dataset": "ds", "scene": P.SCENE_ID, "config_sha256": "0" * 64, "frames": frames,
               "draws": list(dict.fromkeys(r["draw"] for r in frames))}
    os.makedirs(tmp_path / "isaac" / "m3" / "ds")
    (tmp_path / "isaac" / "m3" / "ds" / "frames.json").write_text(json.dumps(listing), encoding="utf-8")
    return f"{P.ISX_OUT}/m3/carryover/stages/ds"

def test_main_writes_every_draw_in_both_flavours(tmp_path, monkeypatch, capsys):
    # one folder per draw and flavour from the draw's first record over the default base (M2 Task 13: the M2 base scene
    # ISX_OUT/m3/scene/<scene>/manifest.json), a line per draw, the summary and one LOG.md line; a second run stops on
    # the first existing folder with the rename instruction
    stages = main_places(tmp_path, monkeypatch)
    D.main(["--dataset", "ds"])
    lines = capsys.readouterr().out.splitlines()
    assert re.fullmatch(r"c900_d00: 24 part prims, 4 bodies hidden, \d+ site items in \d+ meshes", lines[0])
    assert re.fullmatch(r"c900_d01: 6 part prims, 4 bodies hidden, \d+ site items in \d+ meshes", lines[1])
    assert len(lines) == 3 and re.fullmatch(
        rf"ds: 4 stages of 2 draws \(inset and flat\) in {re.escape(stages)}, \d+ s; per flavour 30 part prims "
        r"\(panel 5, formwork 13, rebar 3, prop 8, kicker 1\) and 8 hidden bodies; \d+ site items in \d+ meshes",
        lines[2])
    with open(FIXTURE, encoding="utf-8") as f:
        fixture = json.load(f)
    base = f"{P.ISX_OUT}/m3/scene/{P.SCENE_ID}/manifest.json"
    assert sorted(os.listdir(stages)) == ["c900_d00", "c900_d01"]
    for draw, name in (("c900_d00", "deck"), ("c900_d01", "erection")):
        assert sorted(os.listdir(f"{stages}/{draw}")) == ["flat", "inset", "site"]
        for flavour in D.FLAVOURS:
            with open(f"{stages}/{draw}/{flavour}/manifest.json", encoding="utf-8") as f:
                man = json.load(f)
            assert (man["draw"], man["flavour"], man["base"]["manifest"]) == (draw, flavour, posix(base))
            assert man["scene_draw"] == synthetic_draw(name)["scene_draw"]
            assert man["digest"] == fixture[f"{name}/{flavour}"]
            assert sorted(os.listdir(f"{stages}/{draw}/{flavour}")) == (
                ["dome.hdr", "manifest.json", "stage.usdc"] if flavour == "inset" else ["manifest.json", "stage.usdc"])
    log = (tmp_path / "isaac" / "LOG.md").read_text(encoding="utf-8")
    assert re.fullmatch(
        r"\d{4}-\d\d-\d\d \d\d:\d\d The draw stages \(draw_usd\.py\) of 2 scene draws of ds were written in the inset "
        rf"and flat flavours to {re.escape(stages)}, 4 stages in \d+ s, over the base scene "
        rf"{re.escape(posix(base))}, in the carryover variant \(the browser look, 0 added kinds shown, floor dirt "
        r"off\)\. In each flavour the draws held 30 part prims \(5 panel, 13 formwork, 3 rebar, 8 prop and 1 kicker "
        r"prims\) and hid 8 element bodies\. Each inset stage held its draw's sun and sky dome, with the dome texture "
        r"dome\.hdr beside it, and the flat stages held no light\. Their site layers held \d+ items \([^)]*\) in "
        r"\d+ meshes of \d+ triangles, and the site layers and stages took [\d.]+ MB\.\n", log)
    with pytest.raises(FileExistsError) as err:
        D.main(["--dataset", "ds"])
    assert str(err.value) == P.rename_text(f"{stages}/c900_d00/inset")
    assert (tmp_path / "isaac" / "LOG.md").read_text(encoding="utf-8") == log

def test_main_takes_draws_and_one_flavour(tmp_path, monkeypatch, capsys):
    # --draws (comma separated) and --flavour flat: only that draw's flat folder; --base names another base manifest;
    # the LOG.md line names the lights of the flavours written
    stages = main_places(tmp_path, monkeypatch)
    U.write_scene_usd(S.load_scene(os.path.join(P.SCENES_DIR, P.SCENE_ID)), str(tmp_path / "isx" / "base"),
                      f"{P.ISX_OUT}/m2/textures/textures.json", f"{P.ISX_OUT}/m3/pbr/pbr.json")
    other = str(tmp_path / "isx" / "base" / "manifest.json")
    D.main(["--dataset", "ds", "--draws", "c900_d01", "--flavour", "flat", "--base", other])
    lines = capsys.readouterr().out.splitlines()
    assert re.fullmatch(r"c900_d01: 6 part prims, 4 bodies hidden, \d+ site items in \d+ meshes", lines[0])
    assert lines[1].startswith("ds: 1 stages of 1 draws (flat)")
    assert os.listdir(stages) == ["c900_d01"] and sorted(os.listdir(f"{stages}/c900_d01")) == ["flat", "site"]
    with open(f"{stages}/c900_d01/flat/manifest.json", encoding="utf-8") as f:
        assert json.load(f)["base"]["manifest"] == posix(other)
    with pytest.raises(FileExistsError) as err:          # M3 Task 12: c900_d01's site layer lies over the other base
        D.main(["--dataset", "ds", "--draws", "c900_d00,c900_d01", "--flavour", "inset"])
    assert str(err.value) == P.rename_text(f"{stages}/c900_d01/site") and os.listdir(stages) == ["c900_d01"]
    D.main(["--dataset", "ds", "--draws", "c900_d00,c900_d01", "--flavour", "inset", "--base", other])   # reused
    assert sorted(os.listdir(stages)) == ["c900_d00", "c900_d01"]
    assert sorted(os.listdir(f"{stages}/c900_d00")) == ["inset", "site"]
    assert sorted(os.listdir(f"{stages}/c900_d01")) == ["flat", "inset", "site"]
    log = (tmp_path / "isaac" / "LOG.md").read_text(encoding="utf-8").splitlines()
    assert " element bodies. The flat stages held no light. Their site layers held " in log[0]
    assert (" element bodies. Each inset stage held its draw's sun and sky dome, with the dome texture dome.hdr beside "
            "it. Their site layers held ") in log[1]

def test_main_stops_before_writing(tmp_path, monkeypatch):
    # an existing stage folder of any draw and flavour, records of one draw that disagree on scene_draw or storeys, a
    # draw that frames.json lacks, a key that is no folder name, and a frames.json of another scene: the run stops
    # before any folder is made or any line logged
    stages = main_places(tmp_path, monkeypatch)
    os.makedirs(f"{stages}/c900_d01/flat")
    with pytest.raises(FileExistsError) as err:
        D.main(["--dataset", "ds"])
    assert str(err.value) == P.rename_text(f"{stages}/c900_d01/flat")
    assert os.listdir(stages) == ["c900_d01"] and os.listdir(f"{stages}/c900_d01") == ["flat"]
    with pytest.raises(ValueError, match="c900_d07"):
        D.main(["--dataset", "ds", "--draws", "c900_d07"])
    with pytest.raises(SystemExit):
        D.main(["--dataset", "ds", "--draws", "../c900_d00"])
    frames_json = tmp_path / "isaac" / "m3" / "ds" / "frames.json"
    listing = json.loads(frames_json.read_text(encoding="utf-8"))
    for field, value in (("scene_draw", synthetic_draw("deck", seeds={**DRAW_SEEDS, "geometry": 7})["scene_draw"]),
                         ("storeys", synthetic_draw("erection")["storeys"])):
        changed = copy.deepcopy(listing)
        changed["frames"][1][field] = value                # the deck draw's second record
        frames_json.write_text(json.dumps(changed), encoding="utf-8")
        with pytest.raises(ValueError, match="c900_d00"):
            D.main(["--dataset", "ds", "--draws", "c900_d00"])
    frames_json.write_text(json.dumps({**listing, "scene": "0" * 16}), encoding="utf-8")
    with pytest.raises(ValueError):
        D.main(["--dataset", "ds", "--draws", "c900_d00"])
    changed = copy.deepcopy(listing)                       # both records of the erection draw: storey 0's state
    for record in changed["frames"][2:]:
        record["storeys"][0]["state"] = "formwork_open"
    frames_json.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="c900_d01"):      # checked before the deck draw's stages are written
        D.main(["--dataset", "ds", "--draws", "c900_d00,c900_d01", "--flavour", "inset"])
    assert os.listdir(stages) == ["c900_d01"] and not os.path.exists(tmp_path / "isaac" / "LOG.md")
