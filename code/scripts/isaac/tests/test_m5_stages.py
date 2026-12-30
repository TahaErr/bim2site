"""M5 Task 5: realistic stages for plan draws (m5_stages.py).

For each draw of a samedata plan, M5 builds a site layer and an inset and a flat stage in its own folder
<stages root>/<dataset>/<draw>/ (D:/isaac/out/m5/stages by default) with site_usd.write_site and draw_usd.write_draw over
M3's base scene and with M5's settings: the realistic look, no added kind shown and M3's floor dirt on. Its build
record build.json lies beside them. load_built refuses a build that is stale by render_frames._stale's rules or whose
scene_draw or storey records are not the plan draw's (Review Focus 1), and path_value joins the values of the base
manifest, the draw manifest and site.json. The tests build draw c040_d02 of plan aksam1212 once, into pytest's temp
folder (the module's fixture), and read M3's carryover stages of the same draw without writing under m3.

site_usd.write_site records both groups of site_usd.GROUP_KINDS in every site.json and writes the added kinds' items
into scopes that it hides unless the settings show them, as M3's carryover stages hold them (their site digest, which
test_geometry_equals_m3_carryover compares, covers those meshes). So the brief's "site.json has no group added" is
checked as: the group and each of its kinds are off, and every mesh under the group computes invisible in both stages.
"""
import copy
import hashlib
import json
import os

import pytest
from pxr import Sdf, Usd, UsdGeom, UsdShade

import draw_usd as D
import m5_stages as M
import paths as P
import scene_usd as U
import site_usd as SU
from conftest import NEEDS_SCENE, import_closure, needs_stage

PLAN, DATASET, DRAW = "aksam1212", "gercekci-v2", "c040_d02"
PLAN_FILE = os.path.join(P.PROJECT, "work", "out", "samedata", "plans", PLAN + ".json")
M3_DRAW = f"{P.run_folder('stages', DATASET, 'carryover')}/{DRAW}"      # M3's carryover stages of the draw, read only
M3_BASE = os.path.dirname(M.BASE_MANIFEST)
NEEDS_PLAN = pytest.mark.skipif(not os.path.isfile(PLAN_FILE), reason=f"plan {PLAN} missing")


def needs_build(test):
    """Skip test without the base scene package, plan PLAN or M3's base scene manifest."""
    for mark in (NEEDS_SCENE, NEEDS_PLAN, needs_stage(M.BASE_MANIFEST)):
        test = mark(test)
    return test


def listing(root) -> dict:
    """{path relative to root: sha256 of the file} of every file under root (empty folders leave no entry)."""
    found = {}
    for folder, _, names in os.walk(root):
        for name in names:
            path = os.path.join(folder, name)
            with open(path, "rb") as f:
                found[os.path.relpath(path, root)] = hashlib.sha256(f.read()).hexdigest()
    return found


def labelled(stage) -> dict:
    """{prim path: prim} of every prim of the composed stage that carries a class label."""
    return {str(prim.GetPath()): prim for prim in stage.Traverse() if U.class_label(prim)}


@pytest.fixture(scope="module")
def plan_draw():
    """The draw record of DRAW in plan PLAN ({"key", "scene_draw", "storeys"}), read through plan.read_plan."""
    plan, _ = M.read_plan(PLAN)
    return copy.deepcopy(next(d for d in plan["draws"] if d["key"] == DRAW))


@pytest.fixture(scope="module")
def built(tmp_path_factory, plan_draw):
    """build_draw of plan_draw into a new temp folder, its stages root: {"root", "made" (build_draw's return),
    "plan" ({"name", "sha256"} of PLAN), "m3" (listing of M3's carryover stages of the draw and of M3's base scene
    folder before the build)}."""
    root = str(tmp_path_factory.mktemp("m5_stages"))
    _, sha256 = M.read_plan(PLAN)
    m3 = {folder: listing(folder) for folder in (M3_DRAW, M3_BASE) if os.path.isdir(folder)}
    made = M.build_draw(DATASET, copy.deepcopy(plan_draw), root, plan={"name": PLAN, "sha256": sha256})
    return {"root": root, "made": made, "plan": {"name": PLAN, "sha256": sha256}, "m3": m3}


def load(built, plan_draw):
    """load_built of plan_draw from the fixture's stages root."""
    return M.load_built(DATASET, plan_draw, out_root=built["root"])


def test_settings_and_code_files():
    assert M.SETTINGS == {"look": "realistic", "added": (), "dirt": True}
    assert M.BASE_MANIFEST == "D:/isaac/out/m3/scene/e5127354c1703815/manifest.json"
    assert M.CODE_FILES[0] == "m5_stages.py" and len(M.CODE_FILES) == len(set(M.CODE_FILES))
    assert set(M.CODE_FILES) == import_closure("m5_stages.py")


@needs_build
def test_no_added_kinds_and_dirt_on(built, plan_draw):
    b = load(built, plan_draw)
    site = b["site"]["content"]
    assert site["settings"] == {"look": "realistic", "added": [], "dirt": True}
    assert b["build"]["content"]["settings"] == site["settings"] and b["settings"] == site["settings"]
    added = site["groups"]["added"]
    assert added["on"] is False and [kind for kind, entry in added["kinds"].items() if entry["on"]] == []
    assert site["groups"]["browser"]["on"] is True
    dirt = site["dirt"]                        # the floor dirt binds each slab mesh of the base whole
    slabs = SU.dirt_meshes(b["base"]["content"])
    assert dirt["default"] is True and set(dirt["meshes"]) == set(slabs) != set()
    for flavour in D.FLAVOURS:
        assert b[flavour]["content"]["look"] == "realistic"
        layer = Sdf.Layer.FindOrOpen(b[flavour]["usd"])                     # held: its specs expire with it
        assert layer.GetPrimAtPath(U.LOOKS_PATH).variantSelections[U.LOOK_SET] == "realistic"   # its own selection
        stage = Usd.Stage.Open(b[flavour]["usd"])
        looks = stage.GetPrimAtPath(U.LOOKS_PATH).GetVariantSets().GetVariantSelection(U.LOOK_SET)
        assert looks == "realistic"
        site_meshes = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)
                       and str(p.GetPath()).startswith(SU.SITE_PATH + "/")]
        hidden = {str(p.GetPath()) for p in site_meshes if UsdGeom.Imageable(p).ComputeVisibility() == "invisible"}
        under_added = {str(p.GetPath()) for p in site_meshes
                       if str(p.GetPath()).startswith(SU.GROUP_PATHS["added"] + "/")}
        assert under_added and hidden == under_added, flavour           # added meshes all hidden, browser ones not
        for path, entry in dirt["meshes"].items():
            want = U.material_path(U.DIRT_NAMES[dirt["slabs"][str(slabs[path])]])
            material = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).ComputeBoundMaterial()[0]
            assert str(material.GetPath()) == entry["on"] == want, path
    assert b["build"]["content"]["plan"] == built["plan"]


@needs_build
@needs_stage(f"{M3_DRAW}/inset/stage.usdc")
def test_geometry_equals_m3_carryover(built, plan_draw):
    # the digests (points, classes, hosts and values; materials and lights excluded) of M5's stages and site layer are
    # those of M3's carryover stages of the same draw, and so are the hidden bodies, prims, values, props and site
    # items
    b = load(built, plan_draw)
    for flavour in D.FLAVOURS:
        m3 = P.read_json(f"{M3_DRAW}/{flavour}/manifest.json")
        mine = b[flavour]["content"]
        assert (m3["scene_draw"], m3["look"], mine["look"]) == (plan_draw["scene_draw"], "browser", "realistic")
        assert D.digest(b[flavour]["usd"]) == D.digest(f"{M3_DRAW}/{flavour}/stage.usdc") == m3["digest"]
        assert mine["digest"] == m3["digest"] and mine["digest_sha256"] == m3["digest_sha256"]
        for field in ("effective", "hidden", "deck_hosts", "counts", "path_value", "props"):
            assert mine[field] == m3[field], (flavour, field)
    m3_site = P.read_json(f"{M3_DRAW}/site/site.json")
    site = b["site"]["content"]
    assert SU.site_digest(b["site"]["usd"]) == SU.site_digest(f"{M3_DRAW}/site/site.usdc") == m3_site["digest"]
    for field in ("scene_draw", "layout", "items", "path_value", "counts"):
        assert site[field] == m3_site[field], field
    assert (m3_site["settings"], site["settings"]) == ({"look": "browser", "added": [], "dirt": False},
                                                      {"look": "realistic", "added": [], "dirt": True})
    for folder, before in built["m3"].items():  # nothing under m3 was written
        assert listing(folder) == before, folder


@needs_build
def test_stage_mismatch_stops_before_the_session(built, plan_draw):
    # Review Focus 1: a plan draw whose sun or storey records differ from those the stages were built for stops
    # load_built (engine-free, before any session) with a ValueError naming the draw and what differs; nothing written
    assert load(built, plan_draw)["draw"] == DRAW
    before = listing(built["root"])

    def sun(d):
        d["scene_draw"]["sun_azimuth"] += 1.0

    def elevation(d):
        d["scene_draw"]["sun_elevation"] -= 0.5

    def state(d):
        d["storeys"][4]["state"] = "erection"

    def mixed(d):
        d["storeys"][3]["mixed"] = {"share": 0.5, "frontDir": 0, "frontSeed": 1, "halfShare": 0.5}

    def slab(d):
        d["storeys"][4]["slab_above"] = True

    for change, what in ((sun, "sun_azimuth"), (elevation, "sun_elevation"), (state, "storey 4"),
                         (mixed, "storey 3"), (slab, "storey 4")):
        other = copy.deepcopy(plan_draw)
        change(other)
        with pytest.raises(ValueError, match=f"draw {DRAW}: .*{what}"):
            load(built, other)
    assert listing(built["root"]) == before


@needs_build
def test_existing_draw_folder_is_refused(built, plan_draw, tmp_path):
    # build_draw never writes into an existing draw folder: it stops with the rename instruction before anything is
    # read or written, whether the folder holds a build or nothing
    folder = os.path.join(os.path.abspath(built["root"]), DATASET, DRAW)
    before = listing(built["root"])
    with pytest.raises(FileExistsError) as err:
        M.build_draw(DATASET, copy.deepcopy(plan_draw), built["root"])
    assert str(err.value) == P.rename_text(folder)
    assert listing(built["root"]) == before
    empty = tmp_path / DATASET / DRAW
    empty.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        M.build_draw(DATASET, copy.deepcopy(plan_draw), str(tmp_path))
    assert os.listdir(empty) == [] and os.listdir(tmp_path / DATASET) == [DRAW]


@needs_build
def test_path_value_covers_every_labelled_mesh(built, plan_draw):
    # every labelled prim of the composed inset and flat stages (the base's elements and ground, the draw's parts and
    # the site's meshes, hidden ones included) has its value in path_value, and path_value names nothing else
    b = load(built, plan_draw)
    values = M.path_value(b)
    assert all(type(v) is int and 0 <= v <= SU.MAX_VALUE for v in values.values())
    base, draw, site = (b[name]["content"]["path_value"] for name in ("base", "inset", "site"))
    assert values == {**base, **draw} and site.items() <= draw.items() and not set(base) & set(draw)
    assert values[U.GROUND_PATH] == 0
    for flavour in D.FLAVOURS:
        stage = Usd.Stage.Open(b[flavour]["usd"])                          # held: its prims expire with it
        found = labelled(stage)
        assert set(found) == set(values), flavour
        for path, prim in found.items():
            assert prim.IsA(UsdGeom.Mesh) and len(U.class_label(prim)) == 1, path
            host, element = prim.GetAttribute("cmp:host"), prim.GetAttribute("cmp:id")
            if host:
                assert values[path] == host.Get() + 1, path
            elif element:
                assert values[path] == element.Get() + 1, path
            else:
                assert (path, U.class_label(prim), values[path]) == (U.GROUND_PATH, ["ground"], 0)
    kinds = {path.split("/")[2] for path in values}
    assert kinds == {"Building", "Ground", "Parts", "Site"}


@needs_build
def test_load_built_refuses_a_missing_or_incomplete_build(built, plan_draw, tmp_path):
    # beyond the brief: no draw folder, a folder without build.json and a draw given by its key alone are refused
    with pytest.raises(ValueError, match=f"draw {DRAW}: "):
        M.load_built(DATASET, plan_draw, out_root=str(tmp_path))
    (tmp_path / DATASET / DRAW / "site").mkdir(parents=True)
    with pytest.raises(ValueError, match=f"draw {DRAW}: .*build.json"):
        M.load_built(DATASET, plan_draw, out_root=str(tmp_path))
    with pytest.raises(TypeError, match="plan draw"):
        M.load_built(DATASET, DRAW, out_root=built["root"])
    b = load(built, plan_draw)
    assert (b["dataset"], b["draw"], b["plan_draw"], b["scene_id"]) == (DATASET, DRAW, plan_draw, P.SCENE_ID)
    made = built["made"]
    assert {k: made[k] for k in ("draw", "site", "inset", "flat")} == {
        "draw": DRAW, "site": b["site"]["usd"], "inset": b["inset"]["usd"], "flat": b["flat"]["usd"]}
    assert made["manifests"] == {name: b[name]["sha256"] for name in ("site", "inset", "flat")}
    assert made["seconds"] > 0 and made["record"] == b["build"]["path"]


@needs_build
def test_load_built_refuses_a_stale_build(monkeypatch, tmp_path, plan_draw):
    # beyond the brief: a build of its own (the module's build stays untouched) turns stale when a module of
    # draw_usd.CODE_FILES or site_usd.CODE_FILES has another hash today, and when its inset stage file changes
    M.build_draw(DATASET, copy.deepcopy(plan_draw), str(tmp_path))
    assert M.load_built(DATASET, plan_draw, out_root=str(tmp_path))["draw"] == DRAW
    real = P.code_hashes
    for name, what in (("draw_usd.py", "draw_usd.py"), ("site_extra.py", "site_usd.CODE_FILES")):
        def other(*names, name=name):
            found = real(*names)
            if name in found:
                found[name] = "0" * 16
            return found
        monkeypatch.setattr(P, "code_hashes", other)
        with pytest.raises(ValueError, match=f"draw {DRAW}: .*{what}"):
            M.load_built(DATASET, plan_draw, out_root=str(tmp_path))
    monkeypatch.setattr(P, "code_hashes", real)
    with open(os.path.join(M.draw_folder(DATASET, DRAW, str(tmp_path)), "inset", "stage.usdc"), "ab") as f:
        f.write(b"\0")
    with pytest.raises(ValueError, match=f"draw {DRAW}: its M5 inset stage is stale: its stage file has the sha256"):
        M.load_built(DATASET, plan_draw, out_root=str(tmp_path))


@needs_build
def test_out_root_outside_m5_is_refused(monkeypatch, tmp_path, plan_draw):
    # beyond the brief: a stages root in M3's, M4's or any other milestone's place of ISX_OUT or OUT_DIR is refused
    # before anything is written (the guards alone would let it pass)
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    for root in (tmp_path / "isx" / "m3" / "stages", tmp_path / "isx" / "m4", tmp_path / "out" / "m3",
                 tmp_path / "isx", tmp_path / "out" / "m5x"):
        with pytest.raises(ValueError, match="M5 writes its stages only under"):
            M.build_draw(DATASET, copy.deepcopy(plan_draw), str(root))
    assert os.listdir(tmp_path) == []
    assert M.draw_folder(DATASET, DRAW, str(tmp_path / "isx" / "m5" / "x")) == os.path.join(
        str(tmp_path / "isx" / "m5" / "x"), DATASET, DRAW)


@needs_build
def test_main_builds_missing_draws_and_keeps_built_ones(monkeypatch, tmp_path, plan_draw, capsys):
    # beyond the brief: main builds the missing draws of --draws, keeps a fresh build, writes a run record and a LOG.md
    # line per run, and stops on an existing draw folder that is not a fresh build before anything is written
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    root = str(tmp_path / "stages")
    monkeypatch.setattr(M, "stages_root", lambda: root)
    assert M.main(["--plan", PLAN, "--draws", DRAW]) == 0
    assert M.load_built(DATASET, plan_draw)["draw"] == DRAW
    records = tmp_path / "out" / "m5" / "records" / "stages"
    first = [json.loads((records / name).read_bytes()) for name in sorted(os.listdir(records))]
    _, sha256 = M.read_plan(PLAN)
    assert len(first) == 1 and first[0]["plan"] == {"name": PLAN, "sha256": sha256}
    assert [d["draw"] for d in first[0]["built"]] == [DRAW] and first[0]["kept"] == []
    assert first[0]["built"][0]["bytes"] > 0 and first[0]["built"][0]["seconds"] > 0
    log = (tmp_path / "out" / "LOG.md").read_bytes().decode("utf-8").splitlines()
    assert len(log) == 1 and "m5_stages.py" in log[0] and PLAN in log[0]
    before = listing(root)
    assert M.main(["--plan", PLAN, "--draws", DRAW]) == 0         # a fresh build is kept
    assert listing(root) == before
    second = [json.loads((records / name).read_bytes()) for name in sorted(os.listdir(records))]
    assert len(second) == 2 and [r["kept"] for r in second] in ([[], [DRAW]], [[DRAW], []])
    os.makedirs(os.path.join(root, DATASET, "c000_d00", "site"))
    with pytest.raises(FileExistsError, match="c000_d00") as err:
        M.main(["--plan", PLAN, "--draws", DRAW, "c000_d00"])
    assert str(err.value).count(P.rename_text(os.path.join(root, DATASET, "c000_d00"))) == 1
    with pytest.raises(ValueError, match="c999_d99"):
        M.main(["--plan", PLAN, "--draws", "c999_d99"])
    assert listing(root) == before and len(os.listdir(records)) == 2
    assert len((tmp_path / "out" / "LOG.md").read_bytes().decode("utf-8").splitlines()) == 2
    assert DRAW in capsys.readouterr().out
