"""M5 Task 10: the frame-list renderer (render_list.py), without Isaac Sim; the passes of design 5.12 (M5 Task 25).

render_list reads a samedata plan (plan.read_plan), confirms its base dataset and the plan's config_sha256, groups the
plan's frames by draw (a draw's frames need not be adjacent in a plan), gives each tour sample the time of its camera
sample and loads each draw's M5 build (m5_stages.load_built). Per draw the session opens one root layer per pass, in
design 5.12's order (the user's decisions of 13 Dec 2026), the layers strongest first: the label passes of the variants
given, flat [people, flat stage] and tie [people, inset stage] with site content and flat_nosite [nosite, flat stage]
and tie_nosite [nosite, inset stage] without it; then per render set in the order given its colour pass in each
variant, on the inset stage: varied [sky, material, people] and varied_nosite [sky, material, nosite], single [single,
material, people] and single_nosite [single, material, nosite], even [even, material, people] and even_nosite [even,
material, nosite]. The plain set (a record since that day) stays selectable by name with the site variant alone:
plain_flat [plain, flat stage] and plain_tie [plain, inset stage] after the label passes, and plain [plain, inset
stage]. The overlay layers lie at layer_paths(draw) with their records beside them; a colour pass's raw meta names the
"light" that lit it beside the draw's "sun".

The brief's tests read plan aksam1212 and its built stages under D:/isaac/out/m5/stages (read only); the others use
synthetic layers, stages and records in pytest's temp folder, and the session loop (run) runs with stand-ins for Kit.
Beyond the brief: layer_paths, root_layer, expectations and the overlay read-back, the session loop and its stops, the
import closure and the imports before start(), the command line, and main's checks before start() (the final review's
finding R1): a missing build or one of another plan draw (Review Focus 1) and the overlay records stop main before any
GPU run. Task 25's tests: the pass order with both variants, the layer stacks of the ten passes, layer_paths, the light
field, and the expectations and read-back of the single record (the sun's rotateXYZ among "authored") and of the nosite
record (its "hidden" scopes invisible).
"""
import copy
import json
import os
import sys

import numpy as np
import pytest
from pxr import Sdf, Usd, UsdGeom, UsdLux

import isaac_app as A
import look
import m5_paths as M5P
import nosite
import paths as P
import render_frames as RF
import render_list as RL
import traj_read as T
from conftest import NEEDS_SCENE, import_closure, loaded_on_import, needs_stage, raise_

SAMEDATA = os.path.join(P.PROJECT, "scripts", "samedata")
if SAMEDATA not in sys.path:
    sys.path.append(SAMEDATA)
import plan as PL  # noqa: E402  (scripts/samedata/plan.py, the one reader of plans)

PLAN, DATASET, DRAW = "aksam1212", "gercekci-v2", "c040_d02"
PLAN_FILE = os.path.join(P.PROJECT, "work", "out", "samedata", "plans", PLAN + ".json")
SETS = ("varied", "single", "even")            # the render sets of design 5.12 (m5_paths.SETS)
VARIANTS = ("site", "nosite")                  # with and without site content (m5_paths.VARIANTS)
# the colour passes: each set in each variant (m5_paths.COLOUR_SETS) and the plain set, a record selectable by name
COLOUR = ("varied", "single", "even", "varied_nosite", "single_nosite", "even_nosite", "plain")
# the overlays of each pass, strongest first, and the flavour of its stage (design 5.12 and the ledger rulings)
ORDER = {"flat": (("people",), "flat"), "tie": (("people",), "inset"),
         "flat_nosite": (("nosite",), "flat"), "tie_nosite": (("nosite",), "inset"),
         "plain_flat": (("plain",), "flat"), "plain_tie": (("plain",), "inset"),
         "varied": (("sky", "material", "people"), "inset"), "varied_nosite": (("sky", "material", "nosite"), "inset"),
         "single": (("single", "material", "people"), "inset"),
         "single_nosite": (("single", "material", "nosite"), "inset"),
         "even": (("even", "material", "people"), "inset"), "even_nosite": (("even", "material", "nosite"), "inset"),
         "plain": (("plain",), "inset")}
# design 5.12's ten passes of a draw in its order, both variants and the three sets
TEN = ["flat", "tie", "flat_nosite", "tie_nosite", "varied", "varied_nosite", "single", "single_nosite", "even",
       "even_nosite"]
FIXED_SUN = {"elevation": 42.9275, "azimuth": 53.8356}   # the single set's sun (single_light.variety()'s on the record)
LABEL_FILES = ("labels.npz", "labels.json", "pass.json")
COLOUR_FILES = ("raw.npz", "hdr.npy", "labels.json", "meta.json")
H, W = 4, 6
STAGE_META = {"upAxis": "Z", "metersPerUnit": 1.0, "defaultPrim": "World"}


def needs_plan(test):
    """Skip test without the base scene package, plan PLAN or the built stage of DRAW."""
    built = f"{P.ISX_OUT}/m5/stages/{DATASET}/{DRAW}/build.json"
    for mark in (NEEDS_SCENE, pytest.mark.skipif(not os.path.isfile(PLAN_FILE), reason=f"plan {PLAN} missing"),
                 needs_stage(built)):
        test = mark(test)
    return test


@pytest.fixture(autouse=True)
def keep_argv(monkeypatch):
    """main cuts sys.argv to the script name; the teardown puts pytest's sys.argv back."""
    monkeypatch.setattr(sys, "argv", list(sys.argv))


@pytest.fixture(scope="module")
def plan():
    """Plan PLAN as plan.read_plan reads it, with the sha256 of its bytes."""
    found = PL.read_plan(PLAN)
    return {"plan": found, "sha256": PL.sha256(PL.plan_bytes(found))}


@pytest.fixture(scope="module")
def job():
    """load_job of PLAN with the three render sets in both variants, the defaults (the built stages are read,
    nothing is written)."""
    return RL.load_job(PLAN, SETS)


def entry_of(job, draw):
    return next(d for d in job["draws"] if d["draw"] == draw)


def names_of(sets, variants):
    """A draw's passes for sets and variants by design 5.12's rule, written here from the design: the label passes of
    each variant in the order given, plain_flat and plain_tie when the plain set is among sets, then each set in the
    order given in each variant in the order given (a no-site set named after its set with "_nosite")."""
    labels = {"site": ["flat", "tie"], "nosite": ["flat_nosite", "tie_nosite"]}
    names = [name for variant in variants for name in labels[variant]]
    names += ["plain_flat", "plain_tie"] if "plain" in sets else []
    return names + [name if variant == "site" else name + "_nosite" for name in sets for variant in variants]


def root_of(plan_name, draw, name):
    return P.posix(os.path.join(M5P.m5_folder("layers", "roots", plan_name, draw), name + ".usda"))


def raw_of(plan_name, name, key):
    return P.posix(M5P.m5_folder("raw", plan_name, name, key))


# ------------------------------------------------------------------------------------------------ the brief's tests

@needs_plan
def test_load_job_checks_the_dataset(monkeypatch, tmp_path, plan):
    # a copy of the plan whose config_sha256 differs, in a plans folder of its own: load_job stops with ValueError, and
    # main stops with it before any session, in the run and in the dry run
    bad = dict(plan["plan"], config_sha256="0" * 64)
    folder = tmp_path / "plans"
    folder.mkdir()
    data = PL.plan_bytes(bad)
    (folder / f"{PLAN}.json").write_bytes(data)
    (folder / f"{PLAN}.json.sha256").write_bytes((PL.sha256(data) + "\n").encode("ascii"))
    monkeypatch.setattr(PL, "PLANS_DIR", str(folder))
    calls = []
    monkeypatch.setattr(A, "run_session", lambda *a, **k: calls.append("run_session"))
    monkeypatch.setattr(A, "start", lambda *a, **k: calls.append("start"))
    monkeypatch.setattr(RF, "isaac_release", lambda: calls.append("isaac_release"))
    with pytest.raises(ValueError, match="config_sha256"):
        RL.load_job(PLAN, SETS)
    for argv in (["--plan", PLAN], ["--plan", PLAN, "--dry-run"]):
        with pytest.raises(ValueError, match="config_sha256"):
            RL.main(argv)
    assert calls == []


@needs_plan
def test_frames_grouped_by_draw_without_adjacency(job, plan):
    frames, draws = plan["plan"]["frames"], plan["plan"]["draws"]
    keys = [d["key"] for d in draws]
    assert len(job["draws"]) == 23
    assert [d["draw"] for d in job["draws"]] == list(dict.fromkeys(keys[f["draw"]] for f in frames))
    entry = entry_of(job, DRAW)
    positions = list(range(53, 57)) + list(range(84, 101))
    assert [f["key"] for f in entry["frames"]] == [frames[i]["key"] for i in positions]
    for frame, i in zip(entry["frames"], positions):
        assert set(frame) == {"key", "pose", "exposure", "source", "kind", "t"}
        assert [frame[k] for k in ("pose", "exposure", "source", "kind")] == [
            frames[i][k] for k in ("pose", "exposure", "source", "kind")]
    assert sum(len(d["frames"]) for d in job["draws"]) == len(frames) == 101
    assert entry["built"]["draw"] == DRAW and entry["built"]["plan_draw"] == draws[keys.index(DRAW)]
    assert (job["plan"], job["plan_sha256"], job["dataset"], job["sets"]) == (PLAN, plan["sha256"], DATASET, SETS)
    assert job["variants"] == VARIANTS             # m5_paths.VARIANTS when none are given


@needs_plan
def test_tour_samples_get_their_times(job):
    frames = {f["key"]: f for d in job["draws"] for f in d["frames"]}
    samples = {stem: T.camera_samples(T.read(stem)) for stem in ("robot_browser", "drone_browser")}
    assert frames["robot_browser-0010"]["t"] == samples["robot_browser"][10]["t"]
    tours = [key for key, frame in frames.items() if frame["source"] == "tour"]
    assert len(tours) == 17
    for key, frame in frames.items():
        if frame["source"] == "tour":
            stem, index = key.rsplit("-", 1)
            assert frame["t"] == samples[stem][int(index)]["t"]
        else:
            assert frame["t"] is None


@needs_plan
@pytest.mark.parametrize("sets,variants", [(SETS, VARIANTS), (("even", "varied"), ("site",)),
                                           (("single",), ("nosite",)), (("plain",), ("site",)),
                                           (("varied", "plain"), ("site",)), (("even",), ("nosite", "site"))])
def test_dry_run_order(job, sets, variants):
    # per draw: the label passes of the variants given, plain_flat and plain_tie when the plain set is rendered, then
    # each set in the order given in each variant given; one stage open per pass, and each root layer's sublayers in
    # the layer order, strongest first
    view = dict(job, sets=sets, variants=variants)
    names = names_of(sets, variants)
    lines = RL.dry_run(view)
    assert lines[0] == (f"plan {PLAN} sha256 {job['plan_sha256']} dataset {DATASET} sets {' '.join(sets)} "
                        f"variants {' '.join(variants)}")
    i = 1
    for entry in job["draws"]:
        draw, n = entry["draw"], len(entry["frames"])
        layers = RL.layer_paths(draw)
        assert lines[i] == f"draw {draw} frames {n}"
        i += 1
        for name in names:
            overlays, flavour = ORDER[name]
            assert lines[i] == f"pass {name} draw {draw} flavour {flavour} frames {n}"
            assert lines[i + 1] == "open " + root_of(PLAN, draw, name)
            i += 2
            for sub in [layers[o] for o in overlays] + [entry["built"][flavour]["usd"]]:
                assert lines[i] == "sublayer " + sub
                i += 1
            for frame in entry["frames"]:
                assert lines[i] == "raw " + raw_of(PLAN, name, frame["key"])
                i += 1
    assert lines[i].startswith("total ") and i + 2 == len(lines) and lines[-1].startswith("estimate ")
    words = [line.split(" ", 1)[0] for line in lines]
    assert words.count("open") == words.count("pass") == len(job["draws"]) * len(names)
    assert all(words[k + 1] == "open" for k, word in enumerate(words) if word == "pass")
    items = RL.passes(view)                    # the structured passes say the same
    assert [(item["draw"], item["pass"]) for item in items] == [(e["draw"], n) for e in job["draws"] for n in names]
    for item in items:
        overlays, flavour = ORDER[item["pass"]]
        layers = RL.layer_paths(item["draw"])
        stage = entry_of(job, item["draw"])["built"][flavour]["usd"]
        assert item["overlays"] == [(o, layers[o]) for o in overlays] and item["flavour"] == flavour
        assert item["sublayers"] == [layers[o] for o in overlays] + [stage] and item["stage"] == stage
        assert item["root"] == root_of(PLAN, item["draw"], item["pass"])
        assert item["colour"] == (item["pass"] in COLOUR)


@needs_plan
def test_raw_folders_are_m5(job):
    lines = RL.dry_run(job)
    named = {}
    for line in lines:
        word, _, rest = line.partition(" ")
        if word in ("open", "sublayer", "raw"):
            named.setdefault(word, []).append(rest)
    assert all(P.posix(path).lower().startswith("d:/isaac/out/m5/") for paths in named.values() for path in paths)
    assert len(named["raw"]) == 101 * 10 and len(named["open"]) == 23 * 10      # design 5.12's ten passes
    assert all(P.posix(path).lower().startswith(f"d:/isaac/out/m5/raw/{PLAN}/") for path in named["raw"])
    assert len(set(named["raw"])) == len(named["raw"])
    for path in named["open"] + named["raw"]:
        P.check_writable(path)
        assert not any(mark in P.posix(path).lower() for mark in ("/m3/", "/m4/", "/labels/", "real"))


# ------------------------------------------------------------------------------------------------ beyond the brief

@needs_plan
def test_tour_pose_must_equal_the_trajectory(monkeypatch):
    # a tour whose camera sample no longer has the plan's pose (the tour was written again after the plan) stops
    # load_job with ValueError naming the sample, so that no frame takes another sample's time
    read = T.read

    def moved(stem):
        content = read(stem)
        if stem == "robot_browser":
            arrays = dict(content["arrays"])
            arrays["cam_sample_pose"] = np.array(arrays["cam_sample_pose"], copy=True)
            arrays["cam_sample_pose"][20, 0] += 0.01
            content = {"meta": content["meta"], "arrays": arrays}
        return content

    monkeypatch.setattr(T, "read", moved)
    with pytest.raises(ValueError, match="robot_browser-0020"):
        RL.load_job(PLAN, ("varied",))


@needs_plan
def test_load_job_refuses_unknown_sets_and_draws():
    for sets in ((), ("varied", "varied"), ("clear",), ("varied", "labels"), ("varied_nosite",), "varied"):
        with pytest.raises(ValueError):
            RL.load_job(PLAN, sets)
    for variants in ((), ("site", "site"), ("both",), ("site", "varied"), "site"):
        with pytest.raises(ValueError):
            RL.load_job(PLAN, ("even",), variants=variants)
    with pytest.raises(ValueError, match="the plain set has no no-site variant"):    # a record, with site content only
        RL.load_job(PLAN, ("varied", "plain"))
    with pytest.raises(ValueError, match="c999_d99"):
        RL.load_job(PLAN, ("even",), draws=["c040_d02", "c999_d99"])
    one = RL.load_job(PLAN, ("even",), draws=[DRAW], variants=("nosite",))
    assert [d["draw"] for d in one["draws"]] == [DRAW] and len(one["draws"][0]["frames"]) == 21
    assert (one["sets"], one["variants"]) == (("even",), ("nosite",))
    assert RL.load_job(PLAN, ("plain",), draws=[DRAW], variants=("site",))["sets"] == ("plain",)


def test_pass_order_with_both_variants():
    # design 5.12's order of a draw's passes: the label passes flat and tie, then flat_nosite and tie_nosite, then per
    # render set its colour pass with site content and its no-site twin; the label passes follow the variants given,
    # and the colour sets follow the sets and the variants given
    assert [name for name, _, _ in RL.pass_plan(SETS, VARIANTS)] == TEN
    assert [name for name, _, _ in RL.pass_plan(SETS)] == TEN                     # m5_paths.VARIANTS by default
    assert [name for name, _, _ in RL.pass_plan(SETS, ("site",))] == ["flat", "tie", "varied", "single", "even"]
    assert [name for name, _, _ in RL.pass_plan(SETS, ("nosite",))] == [
        "flat_nosite", "tie_nosite", "varied_nosite", "single_nosite", "even_nosite"]
    assert [name for name, _, _ in RL.pass_plan(("even", "varied"), ("nosite", "site"))] == [
        "flat_nosite", "tie_nosite", "flat", "tie", "even_nosite", "even", "varied_nosite", "varied"]
    assert [name for name, _, _ in RL.pass_plan(("plain",), ("site",))] == [
        "flat", "tie", "plain_flat", "plain_tie", "plain"]                     # the plain set, a record, by name
    for sets, variants in ((SETS, VARIANTS), (("single",), ("site",)), (("even", "plain"), ("site",)),
                           (("varied", "even"), ("nosite",))):
        assert [name for name, _, _ in RL.pass_plan(sets, variants)] == names_of(sets, variants)
        assert RL.colour_sets(sets, variants) == tuple(name for name in names_of(sets, variants) if name in COLOUR)
    assert RL.colour_sets(SETS) == ("varied", "varied_nosite", "single", "single_nosite", "even", "even_nosite")
    assert set(RL.COLOUR_SETS) == set(COLOUR) and RL.RENDER_SETS == SETS + ("plain",)
    for sets, variants, text in ((("plain",), VARIANTS, "the plain set has no no-site variant"),
                                 (("plain", "varied"), ("nosite",), "the plain set has no no-site variant"),
                                 (SETS, (), "variants"), (SETS, ("site", "site"), "variants"),
                                 (SETS, ("all",), "variants"), (SETS, "site", "variants"),
                                 ((), VARIANTS, "render sets"), (("varied_nosite",), VARIANTS, "render sets"),
                                 (("single", "single"), VARIANTS, "render sets")):
        with pytest.raises(ValueError, match=text):
            RL.pass_plan(sets, variants)
        with pytest.raises(ValueError, match=text):
            RL.colour_sets(sets, variants)


def test_layer_stacks_of_the_ten_passes():
    # each pass's overlay layers, strongest first, and its stage, as design 5.12 lists them: flat [people, flat
    # stage], tie [people, inset stage], flat_nosite [nosite, flat stage], tie_nosite [nosite, inset stage], and the
    # colour passes on the inset stage: varied [sky, material, people], varied_nosite [sky, material, nosite], single
    # [single, material, people], single_nosite [single, material, nosite], even [even, material, people] and
    # even_nosite [even, material, nosite]; no pass opens two of the light layers sky, single and even, and no no-site
    # pass opens the people layer
    stacks = {"flat": (["people"], "flat"), "tie": (["people"], "inset"), "flat_nosite": (["nosite"], "flat"),
              "tie_nosite": (["nosite"], "inset"), "varied": (["sky", "material", "people"], "inset"),
              "varied_nosite": (["sky", "material", "nosite"], "inset"),
              "single": (["single", "material", "people"], "inset"),
              "single_nosite": (["single", "material", "nosite"], "inset"),
              "even": (["even", "material", "people"], "inset"),
              "even_nosite": (["even", "material", "nosite"], "inset")}
    plan = RL.pass_plan(SETS, VARIANTS)
    assert [(name, list(overlays), flavour) for name, overlays, flavour in plan] == [
        (name, *stacks[name]) for name in TEN]
    for name, overlays, _ in plan:
        assert len({"sky", "single", "even"} & set(overlays)) <= 1
        assert ("people" in overlays) == (not name.endswith("_nosite")) == ("nosite" not in overlays)
    assert {name: (tuple(o), f) for name, (o, f) in RL.PASS_LAYERS.items()} == ORDER
    assert set(RL.LAYERS) == {"sky", "single", "even", "material", "people", "nosite", "plain"}


def test_layer_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    root = P.posix(str(tmp_path / "isx")) + "/m5/layers"
    found = RL.layer_paths(DRAW)
    # the layer groups varied, single, even, shared and nosite (design 5.12) and plain, the record
    assert found == {"sky": f"{root}/varied/{DRAW}/sky.usda", "single": f"{root}/single/{DRAW}/single.usda",
                     "even": f"{root}/even/{DRAW}/even.usda", "material": f"{root}/shared/{DRAW}/material.usda",
                     "people": f"{root}/shared/{DRAW}/people.usda", "nosite": f"{root}/nosite/{DRAW}/nosite.usda",
                     "plain": f"{root}/plain/{DRAW}/plain.usda"}
    assert {name: RL.layer_record(path) for name, path in found.items()} == {
        name: path[:-len(".usda")] + ".json" for name, path in found.items()}
    assert RL.root_path(PLAN, DRAW, "tie") == f"{root}/roots/{PLAN}/{DRAW}/tie.usda"
    raw = P.posix(str(tmp_path / "isx")) + f"/m5/raw/{PLAN}/varied/c040_f0001"
    assert RL.raw_path(PLAN, "varied", "c040_f0001") == raw
    for bad in ("../x", "c040 d02", "real_d00", ""):
        with pytest.raises(ValueError):
            RL.layer_paths(bad)


# synthetic USD: a stage file in draw_usd's form and overlay layers

GROUP, SCOPE = "/World/Site/Browser", "/World/Site/Browser/worker"   # the browser group and a kind scope in it


def tiny_stage(path, flavour="inset", up="Z"):
    """A small stage file at path: metersPerUnit 1, upAxis up, defaultPrim World, /World with cmp:sceneId SCENE_ID,
    /World/Looks with the look variant set selecting realistic, the Xform scopes GROUP and SCOPE with a site item's mesh
    below them (as site_usd writes the browser's kinds), and in the inset flavour the sun and the sky of look.SUN_PATH
    and look.SKY_PATH at intensity 1. Returns the path with forward slashes."""
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, up)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    world.CreateAttribute("cmp:sceneId", Sdf.ValueTypeNames.String).Set(P.SCENE_ID)
    vset = stage.DefinePrim("/World/Looks", "Scope").GetVariantSets().AddVariantSet("look")
    for value in ("browser", "realistic"):
        vset.AddVariant(value)
    vset.SetVariantSelection("realistic")
    for scope in ("/World/Site", GROUP, SCOPE, SCOPE + "/w0"):
        UsdGeom.Xform.Define(stage, scope)
    UsdGeom.Mesh.Define(stage, SCOPE + "/w0/body")
    if flavour == "inset":
        UsdLux.DistantLight.Define(stage, look.SUN_PATH).CreateIntensityAttr(1.0)
        UsdLux.DomeLight.Define(stage, look.SKY_PATH).CreateIntensityAttr(1.0)
    stage.GetRootLayer().Save()
    return P.posix(str(path))


def overlay(path, opinions=None, meshes=(), sublayers=()):
    """An overlay layer at path: overs of each prim of opinions ({prim: {attribute: (type, value)}}), a defined Mesh at
    each path of meshes (its ancestors below /World defined as Xforms, as the site layer defines the items' scopes in
    a built stage) and the sublayers given. Returns the path with forward slashes."""
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    layer = Sdf.Layer.CreateNew(str(path))
    for prim_path, attributes in (opinions or {}).items():
        spec = Sdf.CreatePrimInLayer(layer, prim_path)
        for name, (type_name, value) in attributes.items():
            Sdf.AttributeSpec(spec, name, type_name).default = value
    for prim_path in meshes:
        spec = Sdf.CreatePrimInLayer(layer, prim_path)
        spec.specifier, spec.typeName = Sdf.SpecifierDef, "Mesh"
        for prefix in Sdf.Path(prim_path).GetPrefixes()[1:-1]:
            parent = layer.GetPrimAtPath(prefix)
            parent.specifier, parent.typeName = Sdf.SpecifierDef, "Xform"
    layer.subLayerPaths = list(sublayers)
    layer.Save()
    return P.posix(str(path))


def sky_opinions(texture, sun=2.5, dome=3.0, colour=(1.0, 0.9, 0.8)):
    """The opinions of a sky layer as sky_var.write_layer authors them, with their record's "authored"."""
    opinions = {look.SUN_PATH: {"inputs:intensity": (Sdf.ValueTypeNames.Float, sun),
                                "inputs:color": (Sdf.ValueTypeNames.Color3f, colour)},
                look.SKY_PATH: {"inputs:texture:file": (Sdf.ValueTypeNames.Asset, Sdf.AssetPath(texture)),
                                "inputs:intensity": (Sdf.ValueTypeNames.Float, dome)}}
    authored = {look.SUN_PATH: {"inputs:intensity": sun, "inputs:color": list(colour)},
                look.SKY_PATH: {"inputs:texture:file": texture, "inputs:intensity": dome}}
    return opinions, authored


def even_opinions(white, dome=1.05):
    """The opinions of an even layer as even_light.write_layer authors them, with its record's light fields."""
    opinions = {look.SUN_PATH: {"inputs:intensity": (Sdf.ValueTypeNames.Float, 0.0)},
                look.SKY_PATH: {"inputs:texture:file": (Sdf.ValueTypeNames.Asset, Sdf.AssetPath(white)),
                                "inputs:intensity": (Sdf.ValueTypeNames.Float, dome)}}
    record = {"layer": "x", "sha256": "0" * 64, "white_file": white, "sun_path": look.SUN_PATH,
              "sky_path": look.SKY_PATH, "sun_intensity": 0.0, "dome_intensity": dome}
    return opinions, record


def single_opinions(texture, sun=FIXED_SUN, intensity=3.2935, dome=0.9364):
    """The opinions of a single layer as single_light.write_layer authors them (the sun's xformOp:rotateXYZ (90 - el, 0,
    az) of the fixed sun, its intensity and colour, the dome's texture and intensity), with its record's "authored"."""
    rotate = (90.0 - sun["elevation"], 0.0, sun["azimuth"])
    opinions = {look.SUN_PATH: {"xformOp:rotateXYZ": (Sdf.ValueTypeNames.Float3, rotate),
                                "inputs:intensity": (Sdf.ValueTypeNames.Float, intensity),
                                "inputs:color": (Sdf.ValueTypeNames.Color3f, (1.0, 1.0, 1.0))},
                look.SKY_PATH: {"inputs:texture:file": (Sdf.ValueTypeNames.Asset, Sdf.AssetPath(texture)),
                                "inputs:intensity": (Sdf.ValueTypeNames.Float, dome)}}
    authored = {look.SUN_PATH: {"xformOp:rotateXYZ": list(rotate), "inputs:intensity": intensity,
                                "inputs:color": [1.0, 1.0, 1.0]},
                look.SKY_PATH: {"inputs:texture:file": texture, "inputs:intensity": dome}}
    return opinions, authored


def single_record(authored, sun=FIXED_SUN):
    """A single layer's record in single_light.write_layer's form, with the fields that render_list reads: "authored"
    and the variety, whose draw is the fixed sun."""
    return {"format": "m5-single-layer/1", "authored": copy.deepcopy(authored),
            "variety": {"sky": "kloofendal_43d_clear_puresky", "weather": "clear", "sky_kind": "clear", "roll": 12,
                        "draw": {"scene_seed": None, **sun}}}


def test_root_layer_puts_the_overlays_over_the_stage(tmp_path):
    stage = tiny_stage(tmp_path / "stage" / "stage.usda")
    strong = overlay(tmp_path / "a.usda", {look.SUN_PATH: {"inputs:intensity": (Sdf.ValueTypeNames.Float, 7.0)}})
    weak = overlay(tmp_path / "b.usda", {look.SUN_PATH: {"inputs:intensity": (Sdf.ValueTypeNames.Float, 3.0)},
                                         look.SKY_PATH: {"inputs:intensity": (Sdf.ValueTypeNames.Float, 5.0)}})
    out = tmp_path / "roots" / "p" / "tie.usda"
    assert RL.root_layer(str(out), stage, [strong, weak]) == P.posix(str(out))
    layer = Sdf.Layer.FindOrOpen(str(out))
    assert list(layer.subLayerPaths) == [strong, weak, stage]
    composed = Usd.Stage.Open(str(out))
    assert {key: composed.GetMetadata(key) for key in STAGE_META} == STAGE_META   # copied from the stage's layer
    assert composed.GetPrimAtPath(look.SUN_PATH).GetAttribute("inputs:intensity").Get() == 7.0  # strongest first
    assert composed.GetPrimAtPath(look.SKY_PATH).GetAttribute("inputs:intensity").Get() == 5.0
    assert composed.GetPrimAtPath("/World").GetAttribute("cmp:sceneId").Get() == P.SCENE_ID
    data = out.read_bytes()
    assert b"\r\n" not in data
    # refusals, each before anything is written
    with pytest.raises(FileExistsError, match="rename"):
        RL.root_layer(str(out), stage, [strong])
    assert out.read_bytes() == data
    nested = overlay(tmp_path / "nested.usda", sublayers=[weak])
    for args, error, text in (((str(tmp_path / "r1.usda"), stage, [strong, nested]), ValueError, "sublayer"),
                              ((str(tmp_path / "r2.usdc"), stage, [strong]), ValueError, "usda"),
                              ((str(tmp_path / "r3.usda"), stage, [str(tmp_path / "gone.usda")]), FileNotFoundError,
                               "gone.usda"),
                              ((str(tmp_path / "r4.usda"), str(tmp_path / "no_stage.usda"), [strong]),
                               FileNotFoundError, "no_stage"),
                              ((str(tmp_path / "r5.usda"), stage, [strong, strong]), ValueError, "twice")):
        with pytest.raises(error, match=text):
            RL.root_layer(*args)
        assert not os.path.lexists(args[0])
    with pytest.raises(PermissionError):
        RL.root_layer("C:/Windows/Temp/m5_root.usda", stage, [strong])


@needs_plan
def test_expectations_from_records(job):
    built = entry_of(job, DRAW)["built"]
    site = RF.site_expect(built["inset"]["content"]["look"], built["site"]["content"])
    mesh = next(iter(site["bindings"]))
    _, authored = sky_opinions("D:/isaac/out/m5/layers/varied/x/sky.hdr")
    _, even = even_opinions("D:/isaac/out/m5/layers/even/white.hdr")
    material = {"expect": {"bindings": {mesh: "/World/M5/Looks/concrete_a", "/World/Building/X": "/World/M5/Looks/b"}}}
    people = {"path_value": {"/World/Site/Browser/worker/w1/m5/body": 12, "/World/Site/Browser/worker/w0/m5/a": 11}}
    plain = {"path_value": {"/World/Site/Browser/debris/d0/m5_plain/part_0": 40},
             "hidden": ["/World/Site/Browser/debris/d0/model"]}
    found = RL.expectations(built, {"sky": {"authored": authored}, "material": material, "people": people})
    assert (found["looks"], found["look"], found["visibility"]) == (site["looks"], "realistic", site["visibility"])
    assert found["bindings"] == {**site["bindings"], **material["expect"]["bindings"]}
    assert found["authored"] == authored and found["prims"] == sorted(people["path_value"])
    assert found["stage"] == STAGE_META
    found = RL.expectations(built, {"even": even, "material": material, "people": people})
    assert found["authored"] == {look.SUN_PATH: {"inputs:intensity": 0.0},
                                 look.SKY_PATH: {"inputs:texture:file": even["white_file"], "inputs:intensity": 1.05}}
    found = RL.expectations(built, {"people": people})                   # a label pass: the stage's own bindings
    assert found["bindings"] == site["bindings"] and found["authored"] == {}
    found = RL.expectations(built, {"plain": plain})
    assert found["prims"] == list(plain["path_value"]) and found["bindings"] == site["bindings"]
    assert found["visibility"] == {**site["visibility"], "/World/Site/Browser/debris/d0/model": "invisible"}
    assert RF.site_expect(built["inset"]["content"]["look"], built["site"]["content"]) == site   # nothing changed
    for records, text in (({"sky": {"authored": authored}, "even": even}, "sky and even"),
                          ({"clouds": {}}, "clouds"),
                          ({"sky": {}}, "authored"),
                          ({"sky": {"authored": {look.SUN_PATH: {"inputs:intensity": None}}}}, "authored"),
                          ({"even": dict(even, sun_path=None)}, "sun_path"),
                          ({"material": {"expect": {}}}, "bindings"),
                          ({"material": {"expect": {"bindings": {mesh: 3}}}}, "bindings"),
                          ({"people": {"path_value": ["/World/x"]}}, "path_value"),
                          ({"plain": dict(plain, hidden="/World/x")}, "hidden"),
                          ({"plain": []}, "plain")):
        with pytest.raises(ValueError, match=text):
            RL.expectations(built, records)


@needs_plan
def test_single_and_nosite_expectations(job):
    # design 5.12: the single record's "authored" holds the sun's xformOp:rotateXYZ (the fixed sun's direction), which
    # the read-back of every opened stage then checks with its intensities and texture; the nosite record's "hidden"
    # scopes (nosite.scopes of the draw's site.json: the browser's kind scopes) must compute invisible, in place of the
    # inherited that site.json gives them, while their group stays inherited; the nosite record needs no path_value
    built = entry_of(job, DRAW)["built"]
    site = RF.site_expect(built["inset"]["content"]["look"], built["site"]["content"])
    _, authored = single_opinions("D:/isaac/out/m5/layers/single/x/single.hdr")
    single = single_record(authored)
    hidden = [entry["scope"] for entry in nosite.scopes(built["site"]["content"])]
    assert hidden and all(site["visibility"][scope] == "inherited" for scope in hidden)
    assert site["visibility"][GROUP] == "inherited"
    material = {"expect": {"bindings": {}}}
    people = {"path_value": {f"{SCOPE}/w1/m5/body": 12}}
    found = RL.expectations(built, {"single": single, "material": material, "people": people})
    assert found["authored"] == authored and "xformOp:rotateXYZ" in found["authored"][look.SUN_PATH]
    assert found["authored"][look.SUN_PATH]["xformOp:rotateXYZ"] == [90.0 - 42.9275, 0.0, 53.8356]
    assert found["visibility"] == site["visibility"] and found["prims"] == sorted(people["path_value"])
    found = RL.expectations(built, {"single": single, "material": material, "nosite": {"hidden": hidden}})
    assert found["visibility"] == {**site["visibility"], **{scope: "invisible" for scope in hidden}}
    assert found["visibility"][GROUP] == "inherited" and found["prims"] == [] and found["authored"] == authored
    found = RL.expectations(built, {"nosite": {"hidden": hidden, "kinds": ["x"]}})     # a label pass without site
    assert found["visibility"] == {**site["visibility"], **{scope: "invisible" for scope in hidden}}
    assert found["authored"] == {} and found["bindings"] == site["bindings"]
    assert RL.expectations(built, {"nosite": {"hidden": []}})["visibility"] == site["visibility"]   # no site items
    _, sky = sky_opinions("D:/isaac/out/m5/layers/varied/x/sky.hdr")
    _, even = even_opinions("D:/isaac/out/m5/layers/even/white.hdr")
    no_rotate = single_record(authored)
    del no_rotate["authored"][look.SUN_PATH]["xformOp:rotateXYZ"]
    short = single_record(authored)
    short["authored"][look.SUN_PATH]["xformOp:rotateXYZ"] = [47.0, 0.0]
    turned = single_record(authored, sun=dict(FIXED_SUN, azimuth=54.8356))      # its draw is not its layer's sun
    for records, text in (({"sky": {"authored": sky}, "single": single}, "the sky and single layers together"),
                          ({"single": single, "even": even}, "the single and even layers together"),
                          ({"single": no_rotate}, "xformOp:rotateXYZ"),
                          ({"single": short}, "xformOp:rotateXYZ"),
                          ({"single": turned}, "rotateXYZ"),
                          ({"single": dict(single, variety={})}, "fixed sun"),
                          ({"single": dict(single, authored={})}, "authored"),
                          ({"single": []}, "single"),
                          ({"nosite": {}}, "hidden"),
                          ({"nosite": {"hidden": SCOPE}}, "hidden"),
                          ({"nosite": {"hidden": [3]}}, "hidden"),
                          ({"nosite": []}, "nosite")):
        with pytest.raises(ValueError, match=text):
            RL.expectations(built, records)


def test_light_of_each_colour_pass():
    # the light that a colour pass's captures are lit by, which its raw meta names beside the draw's sun: the draw's
    # sun under the sky layer (the stage's own DistantLight), the single record's fixed sun under the single layer, none
    # under the even layer (its sun is off) and the draw's sun without a light layer (the plain set)
    scene_draw = {"sun_elevation": 31.5, "sun_azimuth": 101.25, "seeds": {"geometry": 1}}
    draw_sun = {"elevation": 31.5, "azimuth": 101.25}
    _, sky = sky_opinions("x/sky.hdr")
    _, authored = single_opinions("x/single.hdr")
    _, even = even_opinions("x/white.hdr")
    people, nosite_record = {"path_value": {}}, {"hidden": [SCOPE]}
    assert RL.pass_light({"sky": {"authored": sky}, "material": {}, "people": people}, scene_draw) == draw_sun
    assert RL.pass_light({"sky": {"authored": sky}, "material": {}, "nosite": nosite_record}, scene_draw) == draw_sun
    assert RL.pass_light({"single": single_record(authored), "material": {}, "people": people}, scene_draw) == FIXED_SUN
    assert RL.pass_light({"single": single_record(authored), "nosite": nosite_record}, scene_draw) == FIXED_SUN
    assert RL.pass_light({"even": even, "material": {}, "people": people}, scene_draw) is None
    assert RL.pass_light({"plain": {"path_value": {}}}, scene_draw) == draw_sun
    turned = single_record(authored, sun=dict(FIXED_SUN, elevation=40.0))
    with pytest.raises(ValueError, match="rotateXYZ"):
        RL.pass_light({"single": turned}, scene_draw)
    with pytest.raises(ValueError, match="sun"):
        RL.pass_light({"sky": {"authored": sky}}, {"sun_elevation": None, "sun_azimuth": 101.25})


def test_overlay_read_back(tmp_path):
    stage_path = tiny_stage(tmp_path / "stage.usda")
    texture = P.posix(str(tmp_path / "sky.hdr"))
    opinions, authored = sky_opinions(texture)
    sky = overlay(tmp_path / "sky.usda", opinions)
    people = overlay(tmp_path / "people.usda", meshes=["/World/Site/P/w0/body"])
    root = RL.root_layer(str(tmp_path / "root.usda"), stage_path, [sky, people])
    stage = Usd.Stage.Open(root)
    expect = {"authored": authored, "prims": ["/World/Site/P/w0/body"], "stage": dict(STAGE_META)}
    found = RL.read_overlays(stage, expect)
    assert found["prims"] == {"/World/Site/P/w0/body": True} and found["stage"] == STAGE_META
    assert found["authored"][look.SKY_PATH]["inputs:texture:file"] == texture
    assert RL.overlay_difference(found, expect) is None
    json.dumps(found)                                   # the read-back goes into the records as it is
    wrong = copy.deepcopy(expect)
    wrong["authored"][look.SUN_PATH]["inputs:intensity"] = 2.6
    wrong["authored"][look.SKY_PATH]["inputs:texture:file"] = "D:/other/sky.hdr"
    wrong["authored"]["/World/Lights/Moon"] = {"inputs:intensity": 1.0}
    wrong["prims"].append("/World/Site/P/w1/body")
    wrong["stage"]["upAxis"] = "Y"
    text = RL.overlay_difference(RL.read_overlays(stage, wrong), wrong)
    for part in (f"{look.SUN_PATH} inputs:intensity", f"{look.SKY_PATH} inputs:texture:file",
                 "/World/Lights/Moon inputs:intensity", "/World/Site/P/w1/body is missing", "upAxis"):
        assert part in text


# the session loop with stand-ins for Kit

# site.json's fields that the read-back takes: the browser group with one kind scope, SCOPE (the worker kind), which
# the stage shows (inherited) and the nosite layer hides
SITE = {"looks": {"path": "/World/Looks", "set": "look"},
        "groups": {"browser": {"path": GROUP, "on": True, "kinds": {"worker": {"path": SCOPE, "on": True},
                                                                    "prop": {"path": None, "on": True}}}},
        "dirt": {"meshes": {}}, "settings": {"look": "realistic", "added": [], "dirt": True}}


def synthetic_job(tmp_path, sets=SETS, frames_per_draw=(2, 1), variants=VARIANTS):
    """A job of plan fake1213 over two draws whose stages are tiny_stage files, with every overlay layer and record at
    layer_paths(draw) under the temp ISX_OUT (the monkeypatched one), and the frames' poses x = 1, 2, 3, ...: the sky,
    single, even, material, people, nosite and plain layers, the single layer authoring FIXED_SUN's direction and the
    nosite layer hiding SCOPE."""
    draws, x = [], 0.0
    for n, count in enumerate(frames_per_draw):
        draw = f"c00{n + 1}_d00"
        folder = tmp_path / "stages" / draw
        built = {"draw": draw, "scene_id": P.SCENE_ID,
                 "plan_draw": {"key": draw, "scene_draw": {"sun_elevation": 30.0 + n, "sun_azimuth": 100.0}},
                 "build": {"path": P.posix(str(folder / "build.json")), "sha256": "b" * 64},
                 "site": {"content": copy.deepcopy(SITE)}}
        for flavour in ("inset", "flat"):
            usd = tiny_stage(folder / flavour / "stage.usda", flavour)
            built[flavour] = {"path": P.posix(str(folder / flavour / "manifest.json")), "sha256": flavour[0] * 64,
                              "usd": usd, "usd_sha256": flavour[1] * 64,
                              "content": {"look": "realistic", "calibration": {"sun": 1.0, "dome": 1.0}}}
        layers = RL.layer_paths(draw)
        textures = (layers["sky"][:-len(".usda")] + ".hdr", P.posix(M5P.m5_folder("layers", "even")) + "/white.hdr",
                    layers["single"][:-len(".usda")] + ".hdr")
        for texture in textures:                 # the read-back only names them; their bytes are not read
            os.makedirs(os.path.dirname(texture), exist_ok=True)
            if not os.path.exists(texture):
                with open(texture, "xb") as f:
                    f.write(b"#?RADIANCE\n")
        sky, authored = sky_opinions(textures[0], sun=2.0 + n)
        even, even_record = even_opinions(textures[1])
        single, single_authored = single_opinions(textures[2])
        model = f"/World/Site/Q/{draw}/model"     # the plain layer hides it, as plain_site hides M3's models
        records = {"sky": ({"authored": authored}, sky, ()), "even": (even_record, even, ()),
                   "single": (single_record(single_authored), single, ()),
                   "material": ({"expect": {"bindings": {}}}, {}, ()),
                   "people": ({"path_value": {f"/World/Site/P/{draw}/body": 7}}, {}, [f"/World/Site/P/{draw}/body"]),
                   "nosite": ({"format": "m5-nosite/1", "hidden": [SCOPE], "kinds": ["worker"]},
                              {SCOPE: {"visibility": (Sdf.ValueTypeNames.Token, "invisible")}}, ()),
                   "plain": ({"path_value": {f"/World/Site/Q/{draw}/part": 8}, "hidden": [model]},
                             {model: {"visibility": (Sdf.ValueTypeNames.Token, "invisible")}},
                             [f"/World/Site/Q/{draw}/part", model])}
        for name, (record, opinions, meshes) in records.items():
            path = overlay(layers[name], opinions, meshes)
            digest = P.sha256(open(path, "rb").read())
            if name in ("sky", "single", "people", "nosite"):   # the records name their layer in sky_var's form
                record["layer"] = {"path": path, "sha256": digest, "bytes": os.path.getsize(path)}
            elif name in ("even", "material"):     # in even_light's form; the plain record names none
                record.update(layer=path, sha256=digest)
            with open(RL.layer_record(layers[name]), "xb") as f:
                f.write(M5P.record_bytes(record))
        frames = []
        for k in range(count):
            x += 1.0
            frames.append({"key": f"c00{n + 1}_f000{k}", "pose": {"x": x, "y": 0.0, "z": 1.5, "h": 1.5,
                                                                   "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0},
                           "exposure": 0.8, "source": "dataset", "kind": "target", "t": None})
        draws.append({"draw": draw, "frames": frames, "built": built})
    return {"plan": "fake1213", "plan_sha256": "a" * 64, "dataset": DATASET, "sets": tuple(sets),
            "variants": tuple(variants), "draws": draws}


class Kit:
    """Stand-ins for render_frames' and isaac_app's engine calls, logged in order. The captures are made from the
    camera's pose: depth x, HDR 0.1 x, one class and one instance; break_at names a broken rule and the key where it
    breaks ("repeat": the two checked captures differ in depth; "hdr": in the HDR; "stale": the depth does not follow
    the pose)."""

    def __init__(self, monkeypatch, break_at=None):
        self.log, self.pose, self.break_at, self.checked = [], None, break_at or (None, None), {}
        for name in ("open_draw", "attach_rgb", "pose_camera", "release", "capture_both", "checked_capture"):
            monkeypatch.setattr(RF, name, getattr(self, name))
        monkeypatch.setattr(A, "capture", self.label_capture)
        monkeypatch.setattr(RF, "isaac_release", lambda: {"version": "6.2.0.0", "build": "6.2.0-test"})
        monkeypatch.setattr(RF, "versions", lambda isaac: {"python": "3", "usd": "0.25.11"})

    def open_draw(self, app, path, scene_id, first, opened, previous=None):
        self.log.append(("open", path, first["key"], previous is not None))
        if previous is not None:
            opened["release_s"] = 0.01
        opened["stage"] = Usd.Stage.Open(path)
        assert opened["stage"].GetPrimAtPath("/World").GetAttribute("cmp:sceneId").Get() == scene_id
        opened.update(after_reset={"/rtx/post/aa/op": 0}, open_s=0.5, camera="cam", render_product="rp",
                      annotators={}, attach_s=0.1, warm_up_s=[0.1, 0.1, 0.1])
        return opened

    def attach_rgb(self, opened, rgb, first):
        self.log.append(("attach_rgb", first["key"]))
        opened.update(rgb="rgbp", hdr_annotator="hdr", products={"label": "rp", "rgb": "rgbp"}, rgb_attach_s=0.2,
                      rgb_warm_up_s=[0.3, 0.3, 0.3])
        return opened

    def pose_camera(self, cam, record):
        self.log.append(("pose", record["key"]))
        self.pose = record

    def release(self, product, annotators):
        self.log.append(("release", product))
        return 0.02

    def capture(self, hdr, n=0):
        """A capture at the camera's pose; n counts the checked captures of the pose's key in this kind of pass
        (label or colour), 0 for a settle capture."""
        key, x = self.pose["key"], self.pose["pose"]["x"]
        rule, at = self.break_at
        depth = x + (0.5 if rule == "repeat" and key == at and n == 2 else 0.0)
        if rule == "stale" and key == at:
            depth = x - 1.0
        cap = {"rgba": np.full((H, W, 4), 9, np.uint8),
               "sem": (np.full((H, W), 1, np.uint32), {"1": {"class": "column"}}),
               "inst": (np.full((H, W), 2, np.uint32), {"2": "/World/Building/E0001"}),
               "depth": np.full((H, W), depth, np.float32)}
        if hdr:
            value = 0.1 * x + (0.5 if rule == "hdr" and key == at and n == 2 else 0.0)
            cap["hdr"] = np.full((H, W, 4), value, np.float16)
        return cap

    def label_capture(self, annotators, rt_subframes=1):
        self.log.append(("settle", self.pose["key"], "label"))
        return self.capture(False)

    def capture_both(self, opened, rgb):
        self.log.append(("settle", self.pose["key"], "both"))
        return self.capture(True)

    def checked_capture(self, opened, rgb, key, usd):
        self.log.append(("checked", key, usd))
        self.checked[key, usd] = self.checked.get((key, usd), 0) + 1
        return self.capture(usd == "inset", self.checked[key, usd]), {"before_capture": {"usd": usd}}


@pytest.fixture
def roots(monkeypatch, tmp_path):
    """ISX_OUT and OUT_DIR in the temp folder (the run writes root layers, raw folders, its run record and LOG.md)."""
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    return tmp_path


@pytest.mark.parametrize("sets,variants", [(SETS, VARIANTS), (("plain",), ("site",))])
def test_run_renders_every_pass_with_stand_ins(monkeypatch, roots, capsys, sets, variants):
    # design 5.12's ten passes of every draw in their order (both variants of the three sets), or the plain set, a
    # record, by name with the site variant: each from its root layer, read back, with its frames written
    job = synthetic_job(roots, sets=sets, variants=variants)
    kit = Kit(monkeypatch)
    RL.run("app", job)
    names = names_of(sets, variants)
    colour = [name for name in names if name in COLOUR]
    assert names == (TEN if sets == SETS else ["flat", "tie", "plain_flat", "plain_tie", "plain"])
    opens = [entry for entry in kit.log if entry[0] == "open"]
    assert [(path, first) for _, path, first, _ in opens] == [
        (root_of("fake1213", d["draw"], name), d["frames"][0]["key"]) for d in job["draws"] for name in names]
    assert [previous for *_, previous in opens] == [False] + [True] * (len(opens) - 1)
    # per frame: the pose, SETTLE_CAPTURES settle captures, two checked captures; the rgb product per colour pass
    first = job["draws"][0]["frames"][0]["key"]
    assert kit.log[1:4 + RF.SETTLE_CAPTURES] == [("pose", first)] + [
        ("settle", first, "label")] * RF.SETTLE_CAPTURES + [("checked", first, "flat")] * 2
    at = kit.log.index(("open", root_of("fake1213", "c001_d00", colour[0]), first, True))
    assert kit.log[at + 1:at + 5 + RF.SETTLE_CAPTURES] == [("attach_rgb", first), ("pose", first)] + [
        ("settle", first, "both")] * RF.SETTLE_CAPTURES + [("checked", first, "inset")] * 2
    assert sum(1 for entry in kit.log if entry[0] == "attach_rgb") == len(colour) * len(job["draws"])
    assert sum(1 for entry in kit.log if entry == ("release", "rgbp")) == len(colour) * len(job["draws"]) - 1
    for d in job["draws"]:
        scene_draw = d["built"]["plan_draw"]["scene_draw"]
        for name in names:
            root = root_of("fake1213", d["draw"], name)
            overlays, flavour = ORDER[name]
            layers = RL.layer_paths(d["draw"])
            assert list(Sdf.Layer.FindOrOpen(root).subLayerPaths) == [layers[o] for o in overlays] + [
                d["built"][flavour]["usd"]]
            for frame in d["frames"]:
                folder = raw_of("fake1213", name, frame["key"])
                files = LABEL_FILES if name not in COLOUR else COLOUR_FILES
                assert sorted(os.listdir(folder)) == sorted(files)
                record = json.loads(open(os.path.join(folder, files[-1]), encoding="utf-8").read())
                assert (record["key"], record["plan"], record["plan_sha256"], record["draw"]) == (
                    frame["key"], "fake1213", "a" * 64, d["draw"])
                assert record["pass" if name not in COLOUR else "set"] == name
                assert record["root"]["path"] == root and record["root"]["sublayers"] == [
                    layers[o] for o in overlays] + [d["built"][flavour]["usd"]]
                assert [layer["name"] for layer in record["layers"]] == list(overlays)
                assert all(layer["sha256"] == P.sha256(open(layer["path"], "rb").read()) for layer in record["layers"])
                assert record["code"] == P.code_hashes(*RL.CODE_FILES) and record["settle"]["labels"] == "kept"
                assert (record["pose"], record["exposure"], record["t"]) == (frame["pose"], 0.8, None)
                assert record["read_back"]["look"] == "realistic"
                assert bool(record["read_back"]["prims"]) == ("people" in overlays or "plain" in overlays)
                # site.json's scopes compute inherited; the nosite layer hides the kind scope, plain hides M3's model
                visibility = {GROUP: "inherited", SCOPE: "invisible" if "nosite" in overlays else "inherited"}
                if "plain" in overlays:
                    visibility[f"/World/Site/Q/{d['draw']}/model"] = "invisible"
                assert record["read_back"]["visibility"] == visibility
                assert record["stage"]["usd"] == d["built"][flavour]["usd"]
                labels = P.load_npz(os.path.join(folder, files[0]))
                assert labels["depth"].dtype == np.float32 and labels["sem"].dtype == labels["inst"].dtype == np.uint32
                assert float(labels["depth"][0, 0]) == frame["pose"]["x"]
                if name in COLOUR:
                    hdr = open(os.path.join(folder, "hdr.npy"), "rb").read()
                    assert record["hdr_sha256"] == P.sha256(hdr) and record["hdr_nonfinite"] == 0
                    assert record["sun"] == {"sun_elevation": scene_draw["sun_elevation"], "sun_azimuth": 100.0}
                    assert "light" in record
                    if name == "plain":                    # no light layer: the stage's own sun, the draw's
                        assert record["light"] == {"elevation": scene_draw["sun_elevation"], "azimuth": 100.0}
                    assert record["rgb_product"] == json.loads(json.dumps(RF.rgb_choice()))
                    assert record["calibration"] == {"sun": 1.0, "dome": 1.0}
                    assert record["hdr_repeat"]["pixels"] == 0
                else:
                    assert "light" not in record and "sun" not in record
    runs = os.listdir(M5P.m5_folder("records", "render_list"))
    assert len(runs) == 1 and runs[0].startswith("fake1213_")
    run = json.loads(open(os.path.join(M5P.m5_folder("records", "render_list"), runs[0]), encoding="utf-8").read())
    assert run["stop"] is None and run["frames"] == 3 * len(names) and len(run["passes"]) == 2 * len(names)
    assert (run["sets"], run["variants"]) == (list(sets), list(variants))
    assert run["passes"][1]["release_s"] == 0.01 and run["passes"][names.index(colour[0])]["rgb_attach_s"] == 0.2
    log = open(os.path.join(str(roots / "out"), "LOG.md"), encoding="utf-8").read()
    assert "fake1213" in log and log.count("\n") == 1
    out = capsys.readouterr().out
    assert "TIMINGS " in out and f"rendered {3 * len(names)} frames" in out


def test_colour_meta_names_the_light(monkeypatch, roots):
    # every colour raw meta names "light" ({"elevation", "azimuth"}: the sun its captures were lit by) beside the
    # draw's "sun" (design 5.12): the draw's for varied and varied_nosite, the single record's fixed sun for single and
    # single_nosite (the direction that its layer authors, read back at the open), null for even and even_nosite, whose
    # sun is off; a label pass's pass.json names neither
    job = synthetic_job(roots, frames_per_draw=(1, 1))
    Kit(monkeypatch)
    RL.run("app", job)
    for d in job["draws"]:
        scene_draw = d["built"]["plan_draw"]["scene_draw"]
        draw_sun = {"elevation": scene_draw["sun_elevation"], "azimuth": scene_draw["sun_azimuth"]}
        lights = {"varied": draw_sun, "varied_nosite": draw_sun, "single": FIXED_SUN, "single_nosite": FIXED_SUN,
                  "even": None, "even_nosite": None}
        assert draw_sun != FIXED_SUN
        for name in TEN:
            folder = raw_of("fake1213", name, d["frames"][0]["key"])
            if name in lights:
                meta = json.loads(open(os.path.join(folder, "meta.json"), encoding="utf-8").read())
                assert meta["set"] == name and meta["light"] == lights[name], name
                assert meta["sun"] == {"sun_elevation": scene_draw["sun_elevation"], "sun_azimuth": 100.0}
                keys = list(meta)
                assert keys.index("light") == keys.index("sun") + 1            # beside the sun
                rotate = meta["read_back"]["authored"].get(look.SUN_PATH, {}).get("xformOp:rotateXYZ")
                assert (rotate is not None) == name.startswith("single")       # read back from the single layer
            else:
                record = json.loads(open(os.path.join(folder, "pass.json"), encoding="utf-8").read())
                assert record["pass"] == name and "light" not in record and "sun" not in record


@pytest.mark.parametrize("rule,at,text", [("repeat", "c001_f0001", "differ in depth"),
                                          ("hdr", "c002_f0000", "HDR"),
                                          ("stale", "c001_f0001", RF.STALE)])
def test_run_stops_on_a_broken_rule(monkeypatch, roots, rule, at, text):
    # a broken repeat, HDR or stale rule stops the run with a Refusal naming the frame; the frames before it keep
    # their files, the refused frame gets none, and the run record names the stop
    job = synthetic_job(roots, sets=("varied",))
    Kit(monkeypatch, (rule, at))
    with pytest.raises(A.Refusal) as stop:
        RL.run("app", job)
    assert stop.value.key == at and text in stop.value.reason
    refused = "varied" if rule == "hdr" else "flat"
    assert not os.path.lexists(raw_of("fake1213", refused, at))
    assert os.path.isdir(raw_of("fake1213", "flat", "c001_f0000"))
    folder = M5P.m5_folder("records", "render_list")
    run = json.loads(open(os.path.join(folder, os.listdir(folder)[0]), encoding="utf-8").read())
    assert run["stop"]["key"] == at and text in run["stop"]["reason"]


def test_run_stops_when_the_read_back_differs(monkeypatch, roots):
    # an overlay record that names another sky intensity than its layer authors: the read-back after the open stops
    # the run with the pass's first key, before any frame of that pass is captured
    job = synthetic_job(roots, sets=("varied",), frames_per_draw=(1,))
    layers = RL.layer_paths("c001_d00")
    record_path = RL.layer_record(layers["sky"])
    record = json.loads(open(record_path, encoding="utf-8").read())
    record["authored"][look.SUN_PATH]["inputs:intensity"] = 9.0
    os.replace(record_path, record_path + ".old")
    with open(record_path, "xb") as f:
        f.write(M5P.record_bytes(record))
    kit = Kit(monkeypatch)
    with pytest.raises(A.Refusal) as stop:
        RL.run("app", job)
    assert stop.value.key == "c001_f0000" and "inputs:intensity" in stop.value.reason
    assert not os.path.lexists(raw_of("fake1213", "varied", "c001_f0000"))
    assert ("attach_rgb", "c001_f0000") not in kit.log


@pytest.mark.parametrize("case,text", [("texture", "texture files"), ("record", "bindings"),
                                       ("nested", "sublayers")])
def test_run_refuses_a_pass_before_any_open(monkeypatch, roots, case, text):
    # a missing dome texture, a material record without mat_var's bindings or an overlay with sublayers: the session
    # stops with a Refusal naming the pass's first frame before any root layer is written or any stage opened
    job = synthetic_job(roots, sets=("varied",), frames_per_draw=(1,))
    layers = RL.layer_paths("c001_d00")
    if case == "texture":
        texture = layers["sky"][:-len(".usda")] + ".hdr"
        os.replace(texture, texture + ".old")
    elif case == "record":
        record = RL.layer_record(layers["material"])
        os.replace(record, record + ".old")
        with open(record, "xb") as f:
            f.write(M5P.record_bytes({"expect": {}}))
    else:                                        # a new material layer with sublayers, and its record
        record = RL.layer_record(layers["material"])
        for path in (layers["material"], record):
            os.replace(path, path + ".old")
        nested = overlay(layers["material"], sublayers=[layers["people"]])
        with open(record, "xb") as f:
            f.write(M5P.record_bytes({"expect": {"bindings": {}}, "layer": nested,
                                      "sha256": P.sha256(open(nested, "rb").read())}))
    kit = Kit(monkeypatch)
    with pytest.raises(A.Refusal) as stop:
        RL.run("app", job)
    assert stop.value.key == "c001_f0000" and stop.value.reason.startswith("the varied pass of c001_d00: ")
    assert text in stop.value.reason
    assert not any(entry[0] == "open" for entry in kit.log)
    assert not os.path.lexists(M5P.m5_folder("layers", "roots")) and not os.path.lexists(M5P.m5_folder("raw"))


@pytest.mark.parametrize("layer,refused,text", [
    ("single", "single", f"{look.SUN_PATH} xformOp:rotateXYZ reads"),
    ("nosite", "flat_nosite", f"{SCOPE} computes 'inherited', not 'invisible'")])
def test_run_reads_back_the_fixed_sun_and_the_hidden_scopes(monkeypatch, roots, layer, refused, text):
    # a single layer that authors another sun direction than its record names, or a nosite layer that hides nothing
    # while its record lists SCOPE as hidden (each record naming its new layer with its sha256): the read-back after
    # the first open of such a layer stops the run with the pass's first key, and the passes before it keep their files
    job = synthetic_job(roots, sets=("single",), frames_per_draw=(1,))
    path = RL.layer_paths("c001_d00")[layer]
    record_path = RL.layer_record(path)
    record = json.loads(open(record_path, encoding="utf-8").read())
    for old in (path, record_path):
        os.replace(old, old + ".old")
    if layer == "single":
        texture = record["authored"][look.SKY_PATH]["inputs:texture:file"]
        overlay(path, single_opinions(texture, sun=dict(FIXED_SUN, elevation=40.0))[0])
    else:
        overlay(path)
    record["layer"] = {"path": path, "sha256": P.sha256(open(path, "rb").read()), "bytes": os.path.getsize(path)}
    with open(record_path, "xb") as f:
        f.write(M5P.record_bytes(record))
    Kit(monkeypatch)
    with pytest.raises(A.Refusal) as stop:
        RL.run("app", job)
    assert stop.value.key == "c001_f0000" and text in stop.value.reason
    names = names_of(("single",), VARIANTS)
    for name in names:                             # the passes before the refused one, and none from it on
        assert os.path.isdir(raw_of("fake1213", name, "c001_f0000")) == (names.index(name) < names.index(refused))


@pytest.mark.parametrize("layer,refused,text", [
    ("single", "single", "rotateXYZ"), ("nosite", "flat_nosite", "hidden")])
def test_run_refuses_a_single_or_nosite_record_before_any_open(monkeypatch, roots, layer, refused, text):
    # a single record whose fixed sun is not the direction that its layer authors (the meta's light would not be the
    # light), or a nosite record without its hidden scopes: the session stops with a Refusal naming the first pass
    # that opens the layer before any root layer is written or any stage opened
    job = synthetic_job(roots, sets=("single",), frames_per_draw=(1,))
    record_path = RL.layer_record(RL.layer_paths("c001_d00")[layer])
    record = json.loads(open(record_path, encoding="utf-8").read())
    if layer == "single":
        record["variety"]["draw"]["azimuth"] += 90.0
    else:
        del record["hidden"]
    os.replace(record_path, record_path + ".old")
    with open(record_path, "xb") as f:
        f.write(M5P.record_bytes(record))
    kit = Kit(monkeypatch)
    with pytest.raises(A.Refusal) as stop:
        RL.run("app", job)
    assert stop.value.key == "c001_f0000" and stop.value.reason.startswith(f"the {refused} pass of c001_d00: ")
    assert text in stop.value.reason
    assert not any(entry[0] == "open" for entry in kit.log)
    assert not os.path.lexists(M5P.m5_folder("layers", "roots")) and not os.path.lexists(M5P.m5_folder("raw"))


@pytest.mark.parametrize("name,form", [("sky", "sky_var"), ("material", "even_light")])
def test_run_refuses_a_record_of_another_layer(monkeypatch, roots, name, form):
    # a record that names its layer with another sha256 (the layer was written again without its record): the draw
    # stops before its first open, naming its first frame
    job = synthetic_job(roots, sets=("varied",), frames_per_draw=(1,))
    layer = RL.layer_paths("c001_d00")[name]
    os.replace(layer, layer + ".old")
    overlay(layer, {"/World": {"m5:other": (Sdf.ValueTypeNames.Int, 1)}})
    kit = Kit(monkeypatch)
    with pytest.raises(A.Refusal) as stop:
        RL.run("app", job)
    assert stop.value.key == "c001_f0000" and "the record is not this layer's" in stop.value.reason
    assert not any(entry[0] == "open" for entry in kit.log)
    folder = M5P.m5_folder("records", "render_list")
    run = json.loads(open(os.path.join(folder, os.listdir(folder)[0]), encoding="utf-8").read())
    assert run["stop"]["key"] == "c001_f0000" and run["frames"] == 0


# ------------------------------------------------------------------------------------------------ module and command

def test_code_files_are_the_import_closure():
    assert RL.CODE_FILES[0] == "render_list.py" and len(RL.CODE_FILES) == len(set(RL.CODE_FILES))
    assert set(RL.CODE_FILES) == import_closure("render_list.py")


def test_nothing_of_usd_or_the_engine_before_start():
    # Isaac scripts import the modules that import pxr or labels only after start() (ruling R3): render_list's
    # module-level imports load none of them, so main can check the plan before Isaac Sim starts
    found = loaded_on_import("render_list", ("pxr", "omni", "isaacsim", "carb", "labels", "m5_stages", "draw_usd",
                                             "scene_usd", "site_usd", "cv2"))
    assert found == []


def test_parse_args():
    args = RL.parse_args(["--plan", PLAN, "--sets", "even", "plain", "--draws", DRAW, "--dry-run"])
    assert (args.plan, args.sets, args.draws, args.dry_run) == (PLAN, ["even", "plain"], [DRAW], True)
    args = RL.parse_args(["--plan", PLAN])
    assert (args.sets, args.variants, args.draws, args.dry_run) == (None, None, None, False)
    args = RL.parse_args(["--plan", PLAN, "--sets", "single", "varied", "--variants", "nosite"])
    assert (args.sets, args.variants) == (["single", "varied"], ["nosite"])
    for argv in (["--plan", "../x"], ["--plan", PLAN, "--sets", "clear"], [], ["--plan", PLAN, "--draws", "a b"],
                 ["--plan", PLAN, "--sets", "varied_nosite"], ["--plan", PLAN, "--variants", "both"],
                 ["--plan", PLAN, "--variants"]):
        with pytest.raises(SystemExit):
            RL.parse_args(argv)


def test_main_refuses_the_plain_set_without_site_before_start(monkeypatch):
    # the plain set has no no-site variant: --sets plain with the default variants stops main before anything is
    # read, with the reason; --variants site selects it
    no_start(monkeypatch)
    monkeypatch.setattr(RL, "read_plan", lambda name: pytest.fail("main read the plan"))
    for argv in (["--plan", PLAN, "--sets", "plain"], ["--plan", PLAN, "--sets", "plain", "--variants", "nosite"],
                 ["--plan", PLAN, "--sets", "plain", "--dry-run"]):
        with pytest.raises(ValueError, match="the plain set has no no-site variant"):
            RL.main(argv)


@needs_plan
def test_main_dry_run_lists_and_checks_without_writing(monkeypatch, capsys):
    # the dry run prints dry_run's lines and what is missing or already there, writes nothing and returns 1 until
    # every overlay layer and record exists and no output does
    monkeypatch.setattr(A, "run_session", lambda *a, **k: pytest.fail("the dry run started a session"))
    before = {kind: os.path.lexists(M5P.m5_folder(kind)) for kind in ("raw", "layers")}
    code = RL.main(["--plan", PLAN, "--sets", "varied", "--draws", DRAW, "--dry-run"])
    out = capsys.readouterr().out.splitlines()
    lines = RL.dry_run(RL.load_job(PLAN, ("varied",), draws=[DRAW]))
    assert out[:len(lines)] == lines and lines[0].endswith(" sets varied variants site nosite")
    layers = RL.layer_paths(DRAW)
    if not all(os.path.isfile(layers[name]) for name in ("sky", "material", "people", "nosite")):
        assert code == 1 and any(line.startswith("missing ") for line in out[len(lines):])
    assert out[-1].startswith(f"dry run of {PLAN}:")
    assert {kind: os.path.lexists(M5P.m5_folder(kind)) for kind in ("raw", "layers")} == before
    # with Isaac's python (no pxr before start) the dry run says where to run it
    find_spec = RL.importlib.util.find_spec
    monkeypatch.setattr(RL.importlib.util, "find_spec", lambda name, *a: None if name == "pxr" else find_spec(name, *a))
    with pytest.raises(SystemExit, match="project's python"):
        RL.main(["--plan", PLAN, "--dry-run"])


# main's checks before start(), with the M5 roots of ISX_OUT in the temp folder and stand-ins that fail the test when
# main goes on towards Isaac Sim or writes a file

class Started(Exception):
    """Raised by a stand-in for render_frames.isaac_release, the check that main makes last before start()."""


def files_under(root) -> dict:
    """{path relative to root: the file's bytes} of every file under root."""
    found = {}
    for folder, _, names in os.walk(str(root)):
        for name in names:
            path = os.path.join(folder, name)
            with open(path, "rb") as f:
                found[os.path.relpath(path, str(root))] = f.read()
    return found


def no_start(monkeypatch):
    """Stand-ins that fail the test when main calls render_frames.isaac_release, isaac_app.run_session or
    isaac_app.start, or writes through paths.write_new, paths.make_folder or paths.log_line."""
    for owner, name in ((RF, "isaac_release"), (A, "run_session"), (A, "start"), (P, "write_new"),
                        (P, "make_folder"), (P, "log_line")):
        label = f"{owner.__name__}.{name}"
        monkeypatch.setattr(owner, name, lambda *a, label=label, **k: pytest.fail(f"main called {label}"))


def main_overlays(draw) -> dict:
    """The overlay layers of the varied and single sets' passes in both variants (sky, single, material, people and
    nosite) of draw at layer_paths(draw) under the temp ISX_OUT, each with a record that names it, and the sky's and
    the single layer's texture files; returns layer_paths(draw)."""
    layers = RL.layer_paths(draw)
    textures = [layers[name][:-len(".usda")] + ".hdr" for name in ("sky", "single")]
    for texture in textures:
        os.makedirs(os.path.dirname(texture), exist_ok=True)
        with open(texture, "xb") as f:
            f.write(b"#?RADIANCE\n")
    sky, authored = sky_opinions(textures[0])
    single, single_authored = single_opinions(textures[1])
    for name, record, opinions in (("sky", {"authored": authored}, sky), ("material", {"expect": {"bindings": {}}}, {}),
                                   ("people", {"path_value": {f"/World/Site/P/{draw}/body": 7}}, {}),
                                   ("single", single_record(single_authored), single),
                                   ("nosite", {"hidden": [SCOPE], "kinds": ["worker"]},
                                    {SCOPE: {"visibility": (Sdf.ValueTypeNames.Token, "invisible")}})):
        path = overlay(layers[name], opinions)
        with open(path, "rb") as f:
            record["layer"] = {"path": path, "sha256": P.sha256(f.read()), "bytes": os.path.getsize(path)}
        with open(RL.layer_record(path), "xb") as f:
            f.write(M5P.record_bytes(record))
    return layers


def write_build(plan_draw) -> str:
    """A build.json of DATASET's draw plan_draw["key"] that records plan_draw, in that draw's stages folder under the
    temp ISX_OUT (the fields that the checks before a session read); an earlier one is moved aside first. Returns its
    path."""
    folder = M5P.m5_folder("stages", DATASET, plan_draw["key"])
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "build.json")
    n = 1
    while os.path.lexists(f"{path}.{n}"):
        n += 1
    if os.path.lexists(path):
        os.replace(path, f"{path}.{n}")
    with open(path, "xb") as f:
        f.write(M5P.record_bytes({"dataset": DATASET, "draw": plan_draw["key"], "plan_draw": plan_draw}))
    return path


@needs_plan
def test_stage_mismatch_stops_main_before_start(monkeypatch, tmp_path, plan):
    # Review Focus 1 before any GPU run: a draw whose build.json records another scene_draw or other storey records
    # than the plan's draw record, or that has no build.json or no build, stops main with a ValueError naming the draw
    # and the reason before render_frames.isaac_release and isaac_app.run_session, and nothing is written; a build of
    # the plan's own draw record passes every check that main makes before start()
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    main_overlays(DRAW)                          # the layers exist, so only the build can stop main
    record = next(d for d in plan["plan"]["draws"] if d["key"] == DRAW)
    folder = M5P.m5_folder("stages", DATASET, DRAW)
    build = os.path.join(folder, "build.json")
    argv = ["--plan", PLAN, "--sets", "varied", "--draws", DRAW]
    no_start(monkeypatch)

    def sun(d):
        d["scene_draw"]["sun_azimuth"] += 1.0

    def storey(d):
        d["storeys"][4]["state"] = "erection"

    again = "; build it again for this plan draw"
    for step, text in ((sun, f"draw {DRAW}: the plan draw's scene_draw differs .* in sun_azimuth{again}"),
                       (storey, f"draw {DRAW}: the plan draw's storey records differ .* in storey 4{again}"),
                       ("no build.json", f"draw {DRAW}: .* holds no build.json, an unfinished build"),
                       ("no build", f"draw {DRAW}: no M5 build in ")):
        if step == "no build.json":
            os.replace(build, build + ".old")
        elif step == "no build":
            os.replace(folder, folder + ".old")
        else:
            other = copy.deepcopy(record)
            step(other)
            assert write_build(other) == build
        before = files_under(tmp_path)
        with pytest.raises(ValueError, match=text):
            RL.main(argv)
        assert files_under(tmp_path) == before
    write_build(record)
    monkeypatch.setattr(RF, "isaac_release", lambda: raise_(Started()))
    with pytest.raises(Started):                 # every check before start() passed
        RL.main(argv)


@needs_plan
@pytest.mark.parametrize("case,error,text", [("layer", ValueError, "the record is not this layer's"),
                                             ("texture", FileNotFoundError, "the varied pass of c040_d02: .*texture"),
                                             ("record", ValueError, "the varied pass of c040_d02: .*bindings"),
                                             ("single", ValueError, "the single pass of c040_d02: .*rotateXYZ"),
                                             ("nosite", ValueError, "the flat_nosite pass of c040_d02: .*hidden"),
                                             ("single_texture", FileNotFoundError,
                                              "the single pass of c040_d02: .*texture")])
def test_overlay_records_stop_main_before_start(monkeypatch, tmp_path, plan, case, error, text):
    # the overlay checks of the session that need no pxr run in main before start() too: a record that names its layer
    # with another sha256, a missing dome texture or a material record without mat_var's bindings stops main naming the
    # draw before render_frames.isaac_release, and nothing is written (the sublayer check opens the layers with pxr's
    # Sdf, which Isaac's python loads only after start(), so it stays in the session); so do a single record without
    # the sun's rotateXYZ, a nosite record without its hidden scopes and a missing single texture
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    layers = main_overlays(DRAW)
    write_build(next(d for d in plan["plan"]["draws"] if d["key"] == DRAW))
    sets = "single" if case.startswith("single") else "varied"
    if case == "layer":                          # the layer written again without its record
        os.replace(layers["sky"], layers["sky"] + ".old")
        overlay(layers["sky"], {"/World": {"m5:other": (Sdf.ValueTypeNames.Int, 1)}})
    elif case in ("texture", "single_texture"):
        texture = layers["sky" if case == "texture" else "single"][:-len(".usda")] + ".hdr"
        os.replace(texture, texture + ".old")
    else:
        name = {"record": "material", "single": "single", "nosite": "nosite"}[case]
        path = RL.layer_record(layers[name])
        record = json.loads(open(path, encoding="utf-8").read())
        if case == "record":
            record["expect"] = {}
        elif case == "single":
            del record["authored"][look.SUN_PATH]["xformOp:rotateXYZ"]
        else:
            del record["hidden"]
        os.replace(path, path + ".old")
        with open(path, "xb") as f:
            f.write(M5P.record_bytes(record))
    no_start(monkeypatch)
    before = files_under(tmp_path)
    with pytest.raises(error, match=text) as stop:
        RL.main(["--plan", PLAN, "--sets", sets, "--draws", DRAW])
    assert DRAW in str(stop.value) and files_under(tmp_path) == before
