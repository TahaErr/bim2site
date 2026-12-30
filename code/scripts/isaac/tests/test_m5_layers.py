"""M5 Task 20: the overlay layers of a plan's draws (m5_layers.py); the single and nosite layers (M5 Task 25).

m5_layers writes, for each draw of a samedata plan, the overlay layers that render_list opens over M5's built stages,
at render_list.layer_paths(draw), each with its writer's record beside it as <name>.json, all layers of a draw in one
call: the shared material, people and nosite layers always (the label passes flat and tie open the people layer, the
no-site passes the nosite layer, design 5.12), the sky layer with its rolled texture for the varied set, the single
layer with its texture rolled to the fixed sun for the single set, the even layer for the even set (the one white.hdr
in m5_folder("layers", "even")) and the plain layer for the plain set, a record since 13 Dec 2026 written only when
named. A file that would be written and exists already stops the draw, and a plan stops before its first draw, with the
rename instruction.

The tests read draw c039_d04 of plan aksam1212 as M5 built it under D:/isaac/out/m5/stages (read only: two browser
workers, 30 site items and 735 part prims, and its varied sky draws a clear weather) and write only into pytest's temp
folder: m5_paths.m5_folder("layers", ...) is redirected there, while the stages keep their place, and paths.OUT_DIR,
for the run records and LOG.md. The assets are synthetic: two prepared skies as sky_var.prepare records them (a clear
one with its sun and an overcast one), one texture set per family as mat_var.intake records it, one skinned figure
per worker of the draw (test_people_var.write_character, built from that worker's sizes) taken in by
people_var.intake with nothing added, and the single set's sky (single_light.SKY) as sky_var.prepare records it, in a
temporary assets folder to which m5_folder("assets", ...) is redirected. The downloaded assets are never read here.

Beyond the brief: render_list's and post_m5's readers take the layers, the sets pick the layers, white.hdr is kept or
refused, write_plan's run record, its checks of every draw first and of the draws and sets, load_assets, the command
line and the import closure.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os

import cv2
import numpy as np
import pytest
from pxr import Sdf

import clutter
import draw_usd
import even_light as EL
import look
import m5_assets as M5A
import m5_layers as ML
import m5_paths as M5P
import m5_stages
import mat_var as MV
import nosite as NS
import paths as P
import people_var as PV
import plain_site as PS
import post_m5 as PM
import render_list as RL
import scene_pkg
import single_light as SL
import site_extra
import site_usd as SU
import sky_var as SV
from conftest import NEEDS_SCENE, import_closure, needs_stage
from test_people_var import worker, write_character

PLAN, DATASET, DRAW = "aksam1212", "gercekci-v2", "c039_d04"
OTHER = "c062_d01"                             # another draw of the plan, built too
PLAN_FILE = os.path.join(P.PROJECT, "work", "out", "samedata", "plans", PLAN + ".json")
STAGES = f"{P.ISX_OUT}/m5/stages/{DATASET}"
SETS = ("varied", "single", "even", "plain")   # every render set: m5_paths.SETS and the plain set, a record
NAMES = ("sky", "single", "even", "material", "people", "nosite", "plain")
DEFAULT_NAMES = ("sky", "single", "even", "material", "people", "nosite")   # m5_paths.SETS' layers: all but plain
# the files of a draw's layers that name no file of their own place, the same bytes in any folder
SAME_BYTES = ("material.usda", "people.usda", "nosite.usda", "plain.usda", "sky.hdr", "single.hdr", "white.hdr")
REAL_FOLDER = M5P.m5_folder
SKY_W, SKY_H = 64, 32                          # the synthetic skies' size


def needs_draw(test):
    """Skip test without M3's base scene package and manifest, plan PLAN or the M5 builds of DRAW and OTHER."""
    for mark in (NEEDS_SCENE, needs_stage(PLAN_FILE), needs_stage(m5_stages.BASE_MANIFEST),
                 needs_stage(f"{STAGES}/{DRAW}/build.json"), needs_stage(f"{STAGES}/{OTHER}/build.json")):
        test = mark(test)
    return test


def redirect(mp, root, sky_root=None):
    """m5_paths.m5_folder("layers", ...) under root/isx/m5/layers, m5_folder("assets", ...) under sky_root/isx/m5/assets
    (the single set's synthetic sky, single_sky's) or, without sky_root, under root/isx/m5/assets, where nothing lies,
    so that the downloaded assets are never read, and paths.OUT_DIR root/out (the run records and LOG.md); the other
    kinds keep their places, so that the builds are read where M5 built them."""
    root = str(root)

    def m5_folder(kind, *parts):
        found = REAL_FOLDER(kind, *parts)       # its checks of the kind and the names
        if kind == "layers":
            return os.path.join(root, "isx", "m5", kind, *parts)
        if kind == "assets":
            return os.path.join(root if sky_root is None else str(sky_root), "isx", "m5", kind, *parts)
        return found

    mp.setattr(M5P, "m5_folder", m5_folder)
    mp.setattr(P, "OUT_DIR", os.path.join(root, "out"))


def read(path) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def record_of(layer) -> dict:
    return json.loads(read(RL.layer_record(layer)))


def recorded_layer(record) -> tuple:
    """(path, sha256) that a record gives its layer: sky_var's form {"layer": {"path", "sha256"}} or even_light's."""
    layer = record["layer"]
    return (layer["path"], layer["sha256"]) if isinstance(layer, dict) else (layer, record["sha256"])


def files_under(folder) -> dict:
    """{path relative to folder, with forward slashes: bytes} of every file under folder."""
    found = {}
    for top, _, names in os.walk(str(folder)):
        for name in names:
            path = os.path.join(top, name)
            found[os.path.relpath(path, str(folder)).replace(os.sep, "/")] = read(path)
    return found


def rel(path, root) -> str:
    return os.path.relpath(path, str(root)).replace(os.sep, "/")


def write_file(path, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "xb") as f:
        f.write(data)


# ------------------------------------------------------------------------------------------------ synthetic assets

def sky_record(folder, name, kind, sun, tint) -> dict:
    """A prepared sky as sky_var.prepare records it, a SKY_W x SKY_H lat-long image folder/<name>/sky.hdr whose columns
    differ (so that a roll shows), tinted by tint, its sun sun ({"az_deg", "el_deg"}) or None."""
    rows = np.linspace(2.0, 0.2, SKY_H)[:, None, None]
    cols = (1.0 + 0.5 * np.sin(np.linspace(0.0, 2.0 * np.pi, SKY_W, endpoint=False)))[None, :, None]
    data = SV.hdr_bytes((rows * cols * np.array(tint)).astype(np.float32))
    image = SV.decode_hdr(data, name)
    path = os.path.join(str(folder), name, SV.IMAGE_NAME)
    write_file(path, data)
    return {"format": SV.FORMAT, "name": name, "kind": kind, "sun": sun, "mean_radiance": SV.mean_radiance(image),
            "horizon_rgb": SV.horizon_rgb(image), "sha256": sha(data),
            "image": {"path": P.posix(path), "sha256": sha(data), "bytes": len(data), "width": SKY_W, "height": SKY_H}}


def sky_records(folder) -> list:
    """Two prepared skies as sky_var.prepare records them (sky_record): synthetic_clear, its sun at azimuth -36 and
    elevation 50 degrees, and synthetic_overcast without a sun."""
    return [sky_record(folder, "synthetic_clear", "clear", {"az_deg": -36.0, "el_deg": 50.0}, (1.0, 1.0, 1.2)),
            sky_record(folder, "synthetic_overcast", "overcast", None, (0.8, 0.8, 0.8))]


@pytest.fixture(scope="module")
def single_sky(tmp_path_factory):
    """The root of a temporary ISX_OUT whose assets folder holds the single set's sky, single_light.SKY, as
    sky_var.prepare records it (sky_record, with its record sky.json beside it, where sky_var.load_record reads it): its
    sun at the downloaded sky's recorded elevation 42.93 and azimuth -36.16 degrees, so that the single light, a quarter
    turn from that azimuth, rolls it 48 of its 64 columns."""
    root = tmp_path_factory.mktemp("single_sky")
    folder = os.path.join(str(root), "isx", "m5", "assets", "skies")
    record = sky_record(folder, SL.SKY, "clear", {"az_deg": -36.16, "el_deg": 42.93}, (1.0, 0.95, 0.9))
    write_file(os.path.join(folder, SL.SKY, SV.RECORD_NAME), M5P.record_bytes(record))
    return root


def texture_sets(folder) -> dict:
    """{family: [record]}: one texture set per family of mat_var.FAMILIES as mat_var.intake records it, named
    synthetic_<family>, its three maps 4 x 4 RGBA PNGs in folder/<name>/ with their sha256."""
    found = {}
    for n, family in enumerate(MV.FAMILIES):
        name, maps = f"synthetic_{family}", {}
        for k, (kind, file) in enumerate(MV.MAP_NAMES.items()):
            ok, buf = cv2.imencode(".png", np.full((4, 4, 4), (30 * n + 20, 60 + k, 150, 255), np.uint8))
            assert ok
            path = os.path.join(str(folder), name, file)
            write_file(path, buf.tobytes())
            maps[kind] = {"path": P.posix(path), "sha256": sha(buf.tobytes())}
        found[family] = [{"format": MV.SET_FORMAT, "name": name, "family": family, "tile_m": 1.5 + 0.1 * n,
                          "maps": maps, "roughness": {"min": 0.2, "mean": 0.5, "max": 0.8}}]
    return found


def layout_workers(plan_draw) -> list:
    """[(item, side)] of the browser workers of a plan draw's page layout, as people_var.fit_rate takes them."""
    pkg = scene_pkg.load_scene(os.path.join(P.SCENES_DIR, P.SCENE_ID))
    page = clutter.page_layout(pkg, draw_usd._effective(pkg, m5_stages.draw_record(DATASET, plan_draw)),
                               plan_draw["scene_draw"])
    return [(it, page.layout.side[it["id"]]) for it in page.layout.items if it["kind"] == "worker"]


@pytest.fixture(scope="module")
def plan_draw():
    plan, _ = m5_stages.read_plan(PLAN)
    return copy.deepcopy(next(d for d in plan["draws"] if d["key"] == DRAW))


@pytest.fixture(scope="module")
def built(plan_draw):
    return m5_stages.load_built(DATASET, plan_draw)


@pytest.fixture(scope="module")
def assets(tmp_path_factory, plan_draw):
    """The synthetic assets in m5_layers' form {"skies", "textures", "people"}: one figure per worker of DRAW."""
    root = tmp_path_factory.mktemp("m5_layers_assets")
    people = []
    for n, (_, side) in enumerate(layout_workers(plan_draw)):
        name = f"synthetic_{n}"
        people.append(PV.intake(write_character(root / "people", name, side.sizes)["dir"], name, adds=[]))
    return {"skies": sky_records(root / "skies"), "textures": texture_sets(root / "textures"), "people": people}


@pytest.fixture(scope="module")
def runs(tmp_path_factory, assets, single_sky):
    """Every set of DRAW (SETS) written by write_draw into root a and by write_plan (DRAW alone) into root b, each in
    one call."""
    found = {}
    for name in ("a", "b"):
        root = tmp_path_factory.mktemp(f"layers_{name}")
        with pytest.MonkeyPatch.context() as mp:
            redirect(mp, root, single_sky)
            if name == "a":
                result = ML.write_draw(PLAN, DRAW, SETS, assets=assets)
            else:
                result = ML.write_plan(PLAN, SETS, draws=[DRAW], assets=assets)
            found[name] = {"root": root, "result": result, "layers": RL.layer_paths(DRAW), "white": ML.white_path(),
                           "records": M5P.m5_folder("records", ML.RECORDS)}
    return found


# ------------------------------------------------------------------------------------------------ the brief's tests

@needs_draw
def test_writes_each_layer_and_record(runs, built, assets):
    # every layer that layer_paths names for the sets exists with its writer's record beside it, written as
    # m5_paths.record_bytes gives it (LF), and the record's layer and sha256 are the file's; the rolled skies lie beside
    # the sky and single layers, the even layer reads the one white.hdr, the material record keeps mat_var.expect's
    # bindings, and nothing else is written
    run = runs["a"]
    layers, expected = run["layers"], set()
    for name in NAMES:
        layer, record_path = layers[name], RL.layer_record(layers[name])
        data, raw = read(layer), read(record_path)
        record = json.loads(raw)
        assert raw == M5P.record_bytes(record) and b"\r" not in raw and b"\r" not in data
        assert recorded_layer(record) == (layer, sha(data))
        entry = run["result"]["layers"][name]
        assert (entry["path"], entry["sha256"], entry["bytes"]) == (layer, sha(data), len(data))
        assert (entry["record"], entry["record_sha256"]) == (record_path, sha(raw))
        expected |= {layer, record_path}
    sky, even, material = (record_of(layers[name]) for name in ("sky", "even", "material"))
    texture = layers["sky"][:-len(".usda")] + ".hdr"
    assert sky["format"] == SV.LAYER_FORMAT and sky["texture"]["path"] == texture
    assert sky["texture"]["sha256"] == sha(read(texture))
    assert run["white"] == P.posix(os.path.join(str(run["root"]), "isx", "m5", "layers", "even", "white.hdr"))
    assert even["white_file"] == run["white"] and read(run["white"]) == EL.white_hdr()
    assert even["white_sha256"] == sha(EL.white_hdr()) and even["sun_intensity"] == EL.SUN_INTENSITY
    choices = MV.choose(built["plan_draw"]["scene_draw"]["seeds"], assets["textures"])
    assert material["format"] == MV.LAYER_FORMAT
    assert material["expect"] == json.loads(json.dumps(MV.expect(built, choices)))
    assert record_of(layers["people"])["format"] == PV.LAYER_FORMAT
    assert record_of(layers["plain"])["format"] == PS.FORMAT
    assert record_of(layers["nosite"])["format"] == NS.FORMAT
    single = record_of(layers["single"])
    single_texture = P.posix(os.path.join(os.path.dirname(layers["single"]), SL.TEXTURE_NAME))
    assert single["format"] == SL.LAYER_FORMAT and single["texture"]["path"] == single_texture
    assert single["texture"]["sha256"] == sha(read(single_texture))
    written = {P.posix(os.path.join(str(run["root"]), "isx", name)) for name in files_under(run["root"] / "isx")}
    assert written == expected | {texture, single_texture, run["white"]}


@needs_draw
@pytest.mark.parametrize("which", ["texture", "record", "layer", "single_texture", "nosite"])
def test_existing_layer_is_refused(monkeypatch, tmp_path, assets, single_sky, which):
    # a file that write_draw would write exists already (the sky's texture, a record, the even layer, written last,
    # after white.hdr, the single layer's texture or the nosite layer): FileExistsError naming it with the rename
    # instruction, and nothing else of the draw is written, white.hdr included
    redirect(monkeypatch, tmp_path, single_sky)
    layers = RL.layer_paths(DRAW)
    target = {"texture": layers["sky"][:-len(".usda")] + ".hdr", "record": RL.layer_record(layers["material"]),
              "layer": layers["even"], "nosite": layers["nosite"],
              "single_texture": P.posix(os.path.join(os.path.dirname(layers["single"]), SL.TEXTURE_NAME))}[which]
    write_file(target, b"earlier")
    with pytest.raises(FileExistsError) as caught:
        ML.write_draw(PLAN, DRAW, SETS, assets=assets)
    assert P.rename_text(target) in str(caught.value)
    assert files_under(tmp_path) == {rel(target, tmp_path): b"earlier"}
    later = RL.layer_record(layers["plain"])                  # after every target in the order of ML.outputs
    write_file(later, b"earlier")
    with pytest.raises(FileExistsError) as caught:
        ML.write_draw(PLAN, DRAW, SETS, assets=assets)
    assert P.rename_text(target) in str(caught.value) and f"; {later} exist too" in str(caught.value)
    assert files_under(tmp_path) == {rel(target, tmp_path): b"earlier", rel(later, tmp_path): b"earlier"}


@needs_draw
def test_same_draw_same_layers(runs):
    # write_draw into root a and write_plan into root b give the same files: the layers that name no file of their own
    # place (material, people, nosite and plain), the rolled skies and white.hdr byte for byte; the sky, single and even
    # layers and every record once each root is put in one place holder, since they name their files by absolute paths,
    # as the writers author them, and in the sky, single and even records also the sha256 of their layers, whose text
    # holds those paths (the two roots' names have one length, so the layers' sizes agree)
    files = {k: files_under(runs[k]["root"] / "isx") for k in "ab"}
    assert sorted(files["a"]) == sorted(files["b"]) and len(files["a"]) == 17     # 7 layers and records, 3 textures
    held = {}
    for k in "ab":
        top, root = runs[k]["root"] / "isx", P.posix(str(runs[k]["root"])).encode("utf-8")
        own = {}                                 # {record: the sha256 of its layer} of the sky, single and even layers
        for n in ("sky", "single", "even"):
            layer = rel(runs[k]["layers"][n], top)
            own[layer[:-len(".usda")] + ".json"] = sha(files[k][layer]).encode("ascii")
        held[k] = {}
        for name, data in files[k].items():
            if not name.endswith(SAME_BYTES):
                assert root in data, name
            data = data.replace(root, b"<root>")
            held[k][name] = data.replace(own[name], b"<layer sha256>") if name in own else data
    for name in files["a"]:
        if name.endswith(SAME_BYTES):
            assert files["a"][name] == files["b"][name], name
        assert held["a"][name] == held["b"][name], name


@needs_draw
def test_layers_hold_no_sublayers(runs):
    for k in "ab":
        for name in NAMES:
            layer = runs[k]["layers"][name]
            assert read(layer).startswith(b"#usda 1.0")
            assert RL.sublayers_of(layer) == []
            assert list(Sdf.Layer.FindOrOpen(layer).subLayerPaths) == []


@needs_draw
def test_people_and_plain_records_hold_path_value(monkeypatch, runs, built, assets, plan_draw):
    # people.json and plain.json hold their layers' path_value, which post_m5 adds to the build's values (each fitted
    # worker's meshes at id + 1, each browser part at its Xform's id + 1); the varied record holds the sky's roll and
    # radiance scale, sky_var.draw_variety's for the draw's scene seed and stage sun, which post_m5's sky_of reads
    layers = runs["a"]["layers"]
    people, plain, sky = (record_of(layers[name]) for name in ("people", "plain", "sky"))
    site = built["site"]["content"]
    workers = {it["id"] for it in site["items"] if it["cls"] == "worker" and it["kind"] not in site_extra.ADDED_KINDS}
    fitted = {entry["item"] for entry in people["people"]}
    assert len(workers) == 2 and fitted == workers and people["kept"] == []
    assert isinstance(people["path_value"], dict) and people["path_value"]
    for path, value in people["path_value"].items():
        assert value - 1 in fitted and path.startswith(
            f"{SU.GROUP_PATHS['browser']}/worker/{PV.PERSON_NAME.format(value - 1)}/")
    assert people["hidden"] == [SU.item_path("browser", "worker", item) for item in sorted(fitted)]
    entries = PS.entries(site)
    assert isinstance(plain["path_value"], dict) and plain["path_value"]
    plains = {e["plain"]: e["id"] + 1 for e in entries}
    for path, value in plain["path_value"].items():
        assert plains[path.rsplit("/", 1)[0]] == value
    assert {value - 1 for value in plain["path_value"].values()} == {e["id"] for e in entries}
    base = m5_stages.path_value(built)
    for name, record in (("people", people), ("plain", plain)):
        merged = PM.merge_values(base, record["path_value"], DRAW, f"{name}.json")
        assert merged == {**base, **record["path_value"]}
    sun = plan_draw["scene_draw"]
    variety = SV.draw_variety(sun["seeds"]["geometry"], sun["sun_elevation"], sun["sun_azimuth"], assets["skies"])
    assert sky["variety"] == json.loads(json.dumps(variety))
    assert sky["variety"]["roll"] == sky["texture"]["roll"] == variety["roll"] != 0
    assert sky["variety"]["radiance_scale"] == variety["radiance_scale"] > 0
    redirect(monkeypatch, runs["a"]["root"])
    read_back = PM.sky_of("varied", DRAW, sun)
    assert read_back["radiance_scale"] == variety["radiance_scale"]
    source = SV.decode_hdr(read(assets["skies"][0]["image"]["path"]), "source")
    assert np.array_equal(read_back["image"], np.roll(source, variety["roll"], axis=1))


@needs_draw
def test_sky_follows_the_stage_sun(runs, built):
    # draw_sun gives the sun that the built inset stage holds (its DistantLight's rotateXYZ (90 - el, 0, az), read here
    # from the stage file, and its manifest's scene_draw); the sky record is drawn for that sun and rolls the clear
    # sky's sun onto its azimuth within half a column; a build whose stage or plan draw holds another sun is refused
    sun = ML.draw_sun(built)
    stage = Sdf.Layer.FindOrOpen(built["inset"]["usd"])          # held while its spec is read
    rotate = stage.GetAttributeAtPath(f"{look.SUN_PATH}.xformOp:rotateXYZ").default
    assert np.float32(90.0 - sun["elevation"]) == np.float32(rotate[0])
    assert np.float32(sun["azimuth"]) == np.float32(rotate[2])
    scene_draw = built["inset"]["content"]["scene_draw"]
    assert sun == {"elevation": scene_draw["sun_elevation"], "azimuth": scene_draw["sun_azimuth"]}
    sky = record_of(runs["a"]["layers"]["sky"])
    variety = sky["variety"]
    assert variety["draw"]["elevation"] == sun["elevation"] and variety["draw"]["azimuth"] == sun["azimuth"]
    assert variety["weather"] == variety["sky_kind"] == "clear"
    w, k = sky["texture"]["width"], sky["texture"]["roll"]
    rolled = variety["sky_azimuth"] - 360.0 * k / w           # the sky's sun column, moved k columns
    assert abs((rolled - sun["azimuth"] + 180.0) % 360.0 - 180.0) <= 180.0 / w
    other = copy.deepcopy(built)
    other["inset"]["content"]["scene_draw"]["sun_azimuth"] += 1.0
    with pytest.raises(ValueError, match="plan draw"):
        ML.draw_sun(other)
    other["plan_draw"]["scene_draw"]["sun_azimuth"] += 1.0
    with pytest.raises(ValueError, match="rotateXYZ"):
        ML.draw_sun(other)


# ------------------------------------------------------------------------------------------------ beyond the brief

@needs_draw
def test_render_list_takes_the_layers(monkeypatch, runs, built):
    # render_list's dry-run checks find every layer and record of design 5.12's ten passes (the three sets in both
    # variants) and of the plain set's passes, each record naming its layer, every pass's expectations made from them
    # and every texture that they name present
    redirect(monkeypatch, runs["a"]["root"])
    loaded = RL.overlay_records(DRAW, NAMES)
    for sets, variants in ((M5P.SETS, M5P.VARIANTS), (("plain",), ("site",))):
        job = {"plan": PLAN, "sets": sets, "variants": variants,
               "draws": [{"draw": DRAW, "built": built, "frames": []}]}
        assert RL.missing_layers(job) == [] and RL.layer_problems(job) == []
        for _, overlays, _ in RL.pass_plan(sets, variants):
            expect = RL.expectations(built, {name: loaded[name]["content"] for name in overlays})
            assert all(os.path.isfile(path) for path in RL.texture_files(expect))


@needs_draw
def test_writes_the_single_and_nosite_layers(monkeypatch, runs, built, single_sky):
    # one call writes every layer of the draw, the single and nosite layers with the others (design 5.12): the single
    # layer is single_light.write_layer's of single_light.variety(), the fixed light: its record in m5-single-layer/1
    # with the sun's rotateXYZ among "authored", its texture single.hdr beside the layer, rolled a quarter turn (48 of
    # the synthetic sky's 64 columns, as 3072 of 4096), and its fixed sun the colour meta's light; the nosite layer is
    # nosite.write_layer's, hiding the browser's kind scopes of site.json (nosite.scopes) without a path_value; the
    # draw's summary names both
    run = runs["a"]
    layers = run["layers"]
    single, hidden = record_of(layers["single"]), record_of(layers["nosite"])
    redirect(monkeypatch, run["root"], single_sky)
    fixed = SL.variety()
    assert single["format"] == SL.LAYER_FORMAT and single["variety"] == json.loads(json.dumps(fixed))
    texture = P.posix(os.path.join(os.path.dirname(layers["single"]), SL.TEXTURE_NAME))
    assert single["texture"]["path"] == texture and single["texture"]["sha256"] == sha(read(texture))
    assert single["texture"]["roll"] == fixed["roll"] == 48 == SKY_W * 3 // 4
    sun = {"elevation": fixed["draw"]["elevation"], "azimuth": fixed["draw"]["azimuth"]}
    assert single["authored"][look.SUN_PATH]["xformOp:rotateXYZ"] == list(look.sun_rotate_xyz(*sun.values()))
    assert RL.pass_light({"single": single}, built["plan_draw"]["scene_draw"]) == sun
    assert hidden["format"] == NS.FORMAT and hidden["draw"] == DRAW and "path_value" not in hidden
    assert hidden["hidden"] == [entry["scope"] for entry in NS.scopes(built["site"]["content"])] and hidden["hidden"]
    result = run["result"]
    assert list(result["layers"]) == list(NAMES)
    assert result["single"] == {"sky": SL.SKY, "light": sun,
                                "texture": {f: single["texture"][f] for f in ("path", "sha256", "roll")}}
    assert result["nosite"] == {"hidden": hidden["hidden"], "kinds": hidden["kinds"],
                                "items": hidden["counts"]["items"], "meshes": hidden["counts"]["meshes"]}
    site = built["site"]["content"]["items"]          # 30 items: 18 of the browser's kinds, 12 of M3's added kinds
    assert hidden["counts"]["items"] == sum(1 for it in site if it["kind"] not in site_extra.ADDED_KINDS) == 18


def test_sets_pick_the_layers():
    # the shared material, people and nosite layers whatever the sets, and each set's own: sky, single, even and plain
    assert ML.layer_names(SETS) == NAMES
    assert ML.layer_names(M5P.SETS) == DEFAULT_NAMES
    assert ML.layer_names(("varied",)) == ("sky", "material", "people", "nosite")
    assert ML.layer_names(("single",)) == ("single", "material", "people", "nosite")
    assert ML.layer_names(("even",)) == ("even", "material", "people", "nosite")
    assert ML.layer_names(("plain",)) == ("material", "people", "nosite", "plain")
    assert ML.layer_names(("plain", "varied")) == ("sky", "material", "people", "nosite", "plain")
    for bad in ((), ("dusk",), ("even", "even"), "even", ("varied_nosite",)):
        with pytest.raises(ValueError):
            ML.layer_names(bad)


@needs_draw
def test_even_set_keeps_its_white_hdr(monkeypatch, tmp_path, assets):
    # the even set alone writes the even layer and the shared material, people and nosite layers; a white.hdr that is
    # not the white dome stops the draw before anything is written, and one written earlier is checked by even_light's
    # rules and kept as it is
    first, second = tmp_path / "first", tmp_path / "second"
    redirect(monkeypatch, first)
    bad = SV.hdr_bytes(np.full((4, 8, 3), 0.5, np.float32))
    write_file(ML.white_path(), bad)
    with pytest.raises(ValueError, match="white"):
        ML.write_draw(PLAN, DRAW, ("even",), assets=assets)
    assert files_under(first) == {rel(ML.white_path(), first): bad}
    redirect(monkeypatch, second)
    white = ML.white_path()
    write_file(white, EL.white_hdr())
    stamp = os.stat(white).st_mtime_ns
    result = ML.write_draw(PLAN, DRAW, ("even",), assets=assets)
    assert sorted(result["layers"]) == ["even", "material", "nosite", "people"]
    assert result["white"] == {"path": white, "sha256": sha(EL.white_hdr()), "written": False}
    assert result["single"] is None and result["sky"] is None and result["nosite"]["hidden"]
    assert read(white) == EL.white_hdr() and os.stat(white).st_mtime_ns == stamp
    assert record_of(RL.layer_paths(DRAW)["even"])["white_file"] == white
    layers = RL.layer_paths(DRAW)
    assert sorted(files_under(second / "isx")) == sorted(
        [rel(path, second / "isx") for name in ("even", "material", "people", "nosite")
         for path in (layers[name], RL.layer_record(layers[name]))] + [rel(white, second / "isx")])


@needs_draw
def test_write_plan_records_the_run(runs, assets):
    # write_plan's run record in m5_folder("records", "layers") names the plan and its sha256, the sets, each draw's
    # layers and records with their sha256, the assets used and the code; one LOG.md line names the record
    run = runs["b"]
    names = os.listdir(run["records"])
    assert len(names) == 1 and names[0].startswith(f"{PLAN}_") and names[0].endswith(".json")
    path = os.path.join(run["records"], names[0])
    raw = read(path)
    record = json.loads(raw)
    assert raw == M5P.record_bytes(record) and run["result"] == {"path": P.posix(path), **record}
    _, plan_sha256 = m5_stages.read_plan(PLAN)
    assert (record["format"], record["plan"], record["plan_sha256"]) == (ML.RUN_FORMAT, PLAN, plan_sha256)
    assert record["sets"] == list(SETS) and record["stop"] is None and [d["draw"] for d in record["draws"]] == [DRAW]
    for name, entry in record["draws"][0]["layers"].items():
        assert entry["sha256"] == sha(read(entry["path"])) and entry["record_sha256"] == sha(read(entry["record"]))
    assert sorted(record["draws"][0]["layers"]) == sorted(NAMES)
    assert record["assets"]["people"] == [{"name": c["name"], "usd": c["usd"], "sha256": c["files"][c["usd"]]["sha256"],
                                           "adds": []} for c in assets["people"]]
    assert [s["name"] for s in record["assets"]["skies"]] == ["synthetic_clear", "synthetic_overcast"]
    assert record["code"] == P.code_hashes(*ML.CODE_FILES)
    log = read(os.path.join(str(run["root"]), "out", "LOG.md")).decode("utf-8")
    assert log.count("\n") == 1 and "m5_layers.py" in log and names[0] in log


@needs_draw
def test_write_plan_checks_every_draw_first(monkeypatch, tmp_path, assets):
    # a layer of the plan's second draw exists: FileExistsError with the rename instruction before the first draw's
    # layers, the run record or LOG.md are written
    redirect(monkeypatch, tmp_path)
    target = RL.layer_paths(OTHER)["people"]
    write_file(target, b"earlier")
    with pytest.raises(FileExistsError) as caught:
        ML.write_plan(PLAN, SETS, draws=[DRAW, OTHER], assets=assets)
    assert P.rename_text(target) in str(caught.value)
    assert files_under(tmp_path) == {rel(target, tmp_path): b"earlier"}


@needs_draw
def test_write_plan_records_a_stop(monkeypatch, tmp_path, assets, single_sky):
    # a writer's refusal at the plan's second draw stops the run: the first draw's layers stay, the run record names
    # the stop and the draws written, its LOG.md line names the stop, and the refusal is raised again
    redirect(monkeypatch, tmp_path, single_sky)
    write_layer = PS.write_layer

    def refuse(out_path, built):
        if built["draw"] == OTHER:
            raise ValueError("draw c062_d01: a stand-in refusal")
        return write_layer(out_path, built)

    monkeypatch.setattr(PS, "write_layer", refuse)
    with pytest.raises(ValueError, match="stand-in refusal"):
        ML.write_plan(PLAN, SETS, draws=[DRAW, OTHER], assets=assets)
    (name,) = os.listdir(M5P.m5_folder("records", ML.RECORDS))
    record = json.loads(read(os.path.join(M5P.m5_folder("records", ML.RECORDS), name)))
    assert record["stop"] == {"draw": OTHER, "error": "ValueError: draw c062_d01: a stand-in refusal"}
    assert record["selected"] == [DRAW, OTHER] and [d["draw"] for d in record["draws"]] == [DRAW]
    assert all(os.path.isfile(path) for path in ML.outputs(DRAW, NAMES))
    assert not any(os.path.lexists(path) for path in ML.outputs(OTHER, NAMES))
    assert "stopped at draw c062_d01" in read(os.path.join(str(tmp_path), "out", "LOG.md")).decode("utf-8")


@needs_draw
def test_unknown_draws_and_sets_are_refused(monkeypatch, tmp_path, assets):
    redirect(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="no draw"):
        ML.write_plan(PLAN, SETS, draws=["c999_d99"], assets=assets)
    with pytest.raises(ValueError, match="no draw"):
        ML.write_draw(PLAN, "c999_d99", SETS, assets=assets)
    with pytest.raises(ValueError, match="render sets"):
        ML.write_draw(PLAN, DRAW, ("varied", "dusk"), assets=assets)
    with pytest.raises(ValueError, match="skies"):
        ML.write_draw(PLAN, DRAW, SETS, assets={"textures": {}, "people": []})
    assert files_under(tmp_path) == {}


def test_load_assets_reads_the_records(monkeypatch, tmp_path):
    # load_assets takes the skies of the download record (sky_var.load_record), every texture set taken in
    # (mat_var.load_sets) and each character of the download record through people_var.intake with the gear that the
    # statement adds; a statement that names a character twice, leaves one out or names another stops it first
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    skies = sky_records(M5P.m5_folder("assets", "skies"))
    for record in skies:
        write_file(os.path.join(M5P.m5_folder("assets", "skies", record["name"]), SV.RECORD_NAME),
                   M5P.record_bytes(record))
    for family, (record,) in texture_sets(M5P.m5_folder("assets", "textures", MV.INTAKE)).items():
        write_file(os.path.join(M5P.m5_folder("assets", "textures", MV.INTAKE, record["name"]), MV.SET_RECORD),
                   M5P.record_bytes(record))
    _, side, _ = worker(0)
    figure = write_character(M5P.m5_folder("assets", "people"), "synthetic_c", side.sizes)
    items = [{"kind": "skies", "id": "S01", "name": "synthetic_clear", "path": "unused"},
             {"kind": "textures", "id": "synthetic_concrete", "name": "colour.png", "path": "unused"},
             {"kind": "people", "id": "C1", "name": "synthetic_c/synthetic_c.usda", "path": P.posix(figure["usd"])},
             {"kind": "people", "id": "C1", "name": "synthetic_c/textures/skin.png",
              "path": P.posix(os.path.join(figure["dir"], "textures", "skin.png"))},
             {"kind": "skies", "id": "S02", "name": "synthetic_overcast", "path": "unused"}]
    write_file(os.path.join(M5P.m5_folder("records"), "downloads.json"),
               P.json_bytes({"format": "m5-downloads/1", "approved": "test", "items": items}))
    for adds, text in ((None, "--adds"), ({}, "synthetic_c"), ({"synthetic_c": [], "other": []}, "other")):
        with pytest.raises(ValueError, match=text):
            ML.load_assets(adds)
    found = ML.load_assets({"synthetic_c": []})
    assert tuple(found) == tuple(ML.ASSETS) == M5A.ASSET_KINDS
    assert found["skies"] == [json.loads(json.dumps(record)) for record in skies]
    assert found["textures"] == MV.load_sets()
    assert [records[0]["name"] for records in found["textures"].values()] == [f"synthetic_{f}" for f in MV.FAMILIES]
    (character,) = found["people"]
    assert (character["name"], character["usd"], character["adds"]) == ("synthetic_c", P.posix(figure["usd"]), [])


def test_parse_args_and_the_adds_statement():
    args = ML.parse_args(["--plan", "proto1213"])
    assert (args.plan, tuple(args.sets), args.draws, args.adds) == ("proto1213", M5P.SETS, None, None)
    args = ML.parse_args(["--plan", "p", "--sets", "even", "--draws", "c040_d02", "--adds", "a=", "b=helmet,vest"])
    assert (args.sets, args.draws) == (["even"], ["c040_d02"])
    assert ML.adds_statement(args.adds) == {"a": [], "b": ["helmet", "vest"]} and ML.adds_statement(None) is None
    assert ML.parse_args(["--plan", "p", "--sets", "plain", "single"]).sets == ["plain", "single"]
    for bad in (["--plan", "p", "--adds", "a"], ["--plan", "p", "--adds", "a=hat"], ["--plan", "p", "--sets", "dusk"],
                ["--plan", "a/b"], ["--plan", "p", "--adds", "=vest"], ["--plan", "p", "--sets", "varied_nosite"]):
        with pytest.raises(SystemExit):
            ML.parse_args(bad)
    with pytest.raises(ValueError, match="twice"):
        ML.adds_statement([("a", []), ("a", ["vest"])])


@needs_draw
@pytest.mark.parametrize("given,written", [([], DEFAULT_NAMES), (["--sets", "plain"], ("material", "people", "nosite",
                                                                                        "plain"))])
def test_main_writes_the_plan(monkeypatch, tmp_path, assets, single_sky, capsys, given, written):
    # main takes the statement of --adds to load_assets and writes the draws of --draws for --sets, all layers of a draw
    # in one call: by default (m5_paths.SETS) the sky, single, even, material, people and nosite layers, the plain one
    # only when named (plain alone: the material, people, nosite and plain layers), with its run record
    redirect(monkeypatch, tmp_path, single_sky)
    asked = []
    monkeypatch.setattr(ML, "load_assets", lambda adds: asked.append(adds) or assets)
    assert ML.main(["--plan", PLAN, "--draws", DRAW, *given, "--adds", "synthetic_0=", "synthetic_1="]) == 0
    assert asked == [{"synthetic_0": [], "synthetic_1": []}]
    layers = RL.layer_paths(DRAW)
    assert all(os.path.isfile(layers[name]) and os.path.isfile(RL.layer_record(layers[name])) for name in written)
    assert not any(os.path.lexists(layers[name]) for name in NAMES if name not in written)
    assert os.path.lexists(ML.white_path()) == ("even" in written)
    (name,) = os.listdir(M5P.m5_folder("records", ML.RECORDS))
    record = json.loads(read(os.path.join(M5P.m5_folder("records", ML.RECORDS), name)))
    assert record["layers"] == list(written) and list(record["draws"][0]["layers"]) == list(written)
    out = capsys.readouterr().out
    assert DRAW in out and "run record" in out


def test_code_files_are_the_import_closure():
    assert ML.CODE_FILES[0] == "m5_layers.py" and len(ML.CODE_FILES) == len(set(ML.CODE_FILES))
    assert set(ML.CODE_FILES) == import_closure("m5_layers.py")
