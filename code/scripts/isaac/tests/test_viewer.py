"""Tests of viewer.py, the viewer on Isaac Sim (M3 Task 15), in the project environment: its imports and words, the
rows prepare() lists from stage folders, the session-layer switches and look on in-memory pxr stages, open_draw and
close_draw with stand-ins of Isaac's parts, and the loop's opens with the held switches and look."""
from __future__ import annotations

import json
import os
import sys
import time
import types

import numpy as np
import pytest
from pxr import Sdf, Usd, UsdGeom, UsdShade

import isaac_app as A
import paths as P
import render_frames as RF
import view_server as V
import viewer as VW
from conftest import ISAAC_DIR, loaded_on_import

DATASET = "gercekci-v2"
GLOBAL = ("isaacsim", "carb", "omni", "pxr", "labels", "encode", "inset", "scene_usd", "draw_usd", "states", "parts",
          "meshes", "look", "clutter", "site_extra", "shapes", "site_models", "figures", "pbr", "pbr_bake", "site_usd")
# the words that no viewer file may hold, built so that this file does not hold them either
WORDS = ("0.0." + "0.0", "sub" + "process", "os." + "system", "tail" + "scale", "net" + "sh")
SITE = {"groups": {"browser": {"path": "/World/Site/Browser", "label": "Şantiye nesneleri", "on": True,
                               "kinds": {"worker": {"path": "/World/Site/Browser/worker", "label": "işçi",
                                                    "count": 3, "on": True},
                                         "prop_field": {"path": None, "label": "dikme alanı", "count": 0,
                                                        "on": True},
                                         "debris": {"path": "/World/Site/Browser/debris", "label": "moloz",
                                                    "count": 2, "on": True}}},
                   "added": {"path": "/World/Site/Added", "label": "Eklenen nesneler", "on": False,
                             "kinds": {"ladder": {"path": "/World/Site/Added/ladder", "label": "el merdiveni",
                                                  "count": 1, "on": False}}}},
        "dirt": {"label": "zemin kiri", "default": False, "slabs": {"7": 1},
                 "meshes": {"/World/Building/Slab_7": {"off": "/World/Looks/slab", "on": "/World/Looks/slab_dirt_1"}}},
        "looks": {"path": "/World/Looks", "set": "look", "values": ["browser", "realistic"]}}
KINDS = [{"key": "group:browser", "label": "Şantiye nesneleri", "group": "browser", "on": True, "count": 5},
         {"key": "worker", "label": "işçi", "group": "browser", "on": True, "count": 3},
         {"key": "debris", "label": "moloz", "group": "browser", "on": True, "count": 2},
         {"key": "group:added", "label": "Eklenen nesneler", "group": "added", "on": True, "count": 1},
         {"key": "ladder", "label": "el merdiveni", "group": "added", "on": True, "count": 1},
         {"key": "dirt", "label": "zemin kiri", "group": "added", "on": True, "count": 1}]


# helpers

def write_draw(isx, draw: str, milestone: str = "m3", scene_id: str = P.SCENE_ID, inset: bool = True) -> None:
    """A draw's stage folder under isx: its inset stage and manifest over a base manifest of scene_id, and in M3 its
    site.json (SITE)."""
    root = (isx / milestone / "carryover" if milestone == "m3" else isx / milestone) / "stages" / DATASET
    base = isx / milestone / "scene" / scene_id / "manifest.json"
    base.parent.mkdir(parents=True, exist_ok=True)
    base.write_text(json.dumps({"scene_id": scene_id}), encoding="utf-8")
    folder = root / draw
    manifest = {"draw": draw, "base": {"manifest": str(base)}}
    if milestone == "m3":
        (folder / "site").mkdir(parents=True)
        (folder / "site" / "site.json").write_text(json.dumps(SITE, ensure_ascii=False), encoding="utf-8")
        manifest["site"] = {"manifest": str(folder / "site" / "site.json")}
    if inset:
        (folder / "inset").mkdir(parents=True)
        (folder / "inset" / "stage.usdc").write_bytes(b"stand-in")
        (folder / "inset" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def write_frames(out, milestone: str, draws: dict) -> None:
    """frames.json of the milestone with five records per draw: draws {draw: (combination, exposure)}."""
    path = out / milestone / DATASET / "frames.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [{"key": f"{draw[:4]}_f{k:04d}", "draw": draw, "combo": combo, "exposure": exposure}
              for draw, (combo, exposure) in draws.items() for k in range(5)]
    path.write_text(json.dumps({"frames": frames}), encoding="utf-8")


@pytest.fixture
def places(tmp_path, monkeypatch):
    out, isx = tmp_path / "out", tmp_path / "isx"
    monkeypatch.setattr(P, "OUT_DIR", str(out))
    monkeypatch.setattr(P, "ISX_OUT", str(isx))
    return out, isx


def site_stage() -> Usd.Stage:
    """An in-memory stage with the site scopes and the slab mesh of SITE and the looks' variant set (browser selected
    in the root layer)."""
    stage = Usd.Stage.CreateInMemory()
    for path in ("/World", "/World/Site", "/World/Site/Browser", "/World/Site/Added", "/World/Site/Browser/worker",
                 "/World/Site/Browser/debris", "/World/Site/Added/ladder"):
        UsdGeom.Xform.Define(stage, path)                            # every scope an Xform, as site_usd writes them
    slab = UsdGeom.Mesh.Define(stage, "/World/Building/Slab_7")
    looks = UsdGeom.Scope.Define(stage, "/World/Looks").GetPrim()
    for name in ("slab", "slab_dirt_1"):
        UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    slab.GetPrim().CreateRelationship("material:binding").SetTargets([Sdf.Path("/World/Looks/slab")])
    vset = looks.GetVariantSets().AddVariantSet("look")
    for value in ("browser", "realistic"):
        vset.AddVariant(value)
    vset.SetVariantSelection("browser")
    return stage


def row_of_site() -> dict:
    return VW.row_of("c040_d02", "x/stage.usdc", "Sahne 1", SITE)


# the module

def test_viewer_imports():
    assert loaded_on_import("viewer", GLOBAL) == []
    assert loaded_on_import("viewer", ("isaac_app", "render_frames", "view_server")) == [
        "isaac_app", "render_frames", "view_server"]


def test_no_network_commands():
    for name in ("view_server.py", "viewer.py", os.path.join("tests", "test_view_server.py"),
                 os.path.join("tests", "test_viewer.py")):
        with open(os.path.join(ISAAC_DIR, name), encoding="utf-8") as f:
            text = f.read().lower()
        assert [word for word in WORDS if word in text] == [], name


def test_parse_args():
    args = VW.parse_args([])
    assert (args.dataset, args.milestone, args.variant) == ("gercekci-v2", "m3", "carryover")
    args = VW.parse_args(["--milestone", "m2"])
    assert (args.milestone, args.variant) == ("m2", None)          # M2's stages have no variant
    for bad in (["--milestone", "m4"], ["--variant", "other"], ["--dataset", "a/b"]):
        with pytest.raises(SystemExit):
            VW.parse_args(bad)


def test_row_of_site():
    row = row_of_site()
    assert row["kinds"] == KINDS                                    # every switch on at open; kinds without items out
    assert row["paths"] == {"group:browser": "/World/Site/Browser", "worker": "/World/Site/Browser/worker",
                            "debris": "/World/Site/Browser/debris", "group:added": "/World/Site/Added",
                            "ladder": "/World/Site/Added/ladder"}
    assert row["dirt"] == SITE["dirt"]["meshes"] and row["looks"] == SITE["looks"]
    assert row["choices"] == [{"key": "realistic", "label": "Gerçekçi"},
                              {"key": "browser", "label": "Tarayıcıdaki gibi"}]
    bare = VW.row_of("c000_d00", "y/stage.usdc", "Sahne 2", None)   # an M2 stage
    assert (bare["kinds"], bare["paths"], bare["dirt"], bare["looks"], bare["choices"]) == ([], {}, {}, None, [])


def test_row_of_groups_without_items():
    # site_usd writes no scope for a group without items: no switch for an empty browser group, and for an empty added
    # group with floor dirt the master switch only, without a scope to hide
    empty = json.loads(json.dumps(SITE))
    for group in empty["groups"].values():
        for kind in group["kinds"].values():
            kind["count"], kind["path"] = 0, None
    row = VW.row_of("c000_d01", "z/stage.usdc", "Sahne 3", empty)
    assert row["kinds"] == [{"key": "group:added", "label": "Eklenen nesneler", "group": "added", "on": True,
                             "count": 0},
                            {"key": "dirt", "label": "zemin kiri", "group": "added", "on": True, "count": 1}]
    assert row["paths"] == {"group:added": None}
    stage = site_stage()
    VW.apply_kinds(stage, row, {"group:added": False, "dirt": True})
    assert stage.GetSessionLayer().GetAttributeAtPath("/World/Site/Added.visibility") is None
    binding = stage.GetPrimAtPath("/World/Building/Slab_7").GetRelationship("material:binding")
    assert [str(t) for t in binding.GetTargets()] == ["/World/Looks/slab"]
    VW.apply_kinds(stage, row, {"group:added": True, "dirt": True})
    assert [str(t) for t in binding.GetTargets()] == ["/World/Looks/slab_dirt_1"]


def test_prepare_rows(places):
    out, isx = places
    write_draw(isx, "c000_d06")
    write_draw(isx, "c040_d02")
    write_draw(isx, "c052_d09", inset=False)                        # no inset stage: not listed
    write_draw(isx, "c062_d01")                                     # not in frames.json: not listed
    write_frames(out, "m3", {"c000_d06": (0, 0.4), "c040_d02": (40, 0.9), "c052_d09": (52, 0.5)})
    plan = VW.prepare(VW.parse_args([]))
    assert [row["draw"] for row in plan["rows"]] == ["c000_d06", "c040_d02"]
    assert [row["label"] for row in plan["rows"]] == ["Sahne 1, bina tamamen beton", "Sahne 2"]
    assert plan["exposure"] == pytest.approx(0.5) and plan["start"] == 1       # the median; START_DRAW first
    assert plan["rows"][1]["kinds"] == KINDS and plan["rows"][1]["path"].endswith("c040_d02/inset/stage.usdc")
    write_draw(isx, "c067_d03", scene_id="d0000000000000000")           # another scene: refused
    write_frames(out, "m3", {"c000_d06": (0, 0.4), "c067_d03": (67, 0.9)})
    with pytest.raises(ValueError, match="c067_d03"):
        VW.prepare(VW.parse_args([]))


def test_prepare_rows_of_m2(places):
    out, isx = places
    write_draw(isx, "c000_d00", milestone="m2")
    write_frames(out, "m2", {"c000_d00": (0, 0.7)})
    plan = VW.prepare(VW.parse_args(["--milestone", "m2"]))
    assert [(row["draw"], row["kinds"], row["looks"]) for row in plan["rows"]] == [("c000_d00", [], None)]


def test_apply_kinds_session_layer():
    stage, row = site_stage(), row_of_site()
    root = stage.GetRootLayer().ExportToString()
    binding = stage.GetPrimAtPath("/World/Building/Slab_7").GetRelationship("material:binding")
    VW.apply_kinds(stage, row, {"group:added": True, "worker": False, "dirt": True})
    assert [str(t) for t in binding.GetTargets()] == ["/World/Looks/slab_dirt_1"]
    VW.apply_kinds(stage, row, {"group:added": False, "worker": False, "dirt": True})
    assert stage.GetRootLayer().ExportToString() == root
    session = stage.GetSessionLayer()
    assert session.GetAttributeAtPath("/World/Site/Added.visibility").default == "invisible"
    assert session.GetAttributeAtPath("/World/Site/Browser/worker.visibility").default == "invisible"
    image = UsdGeom.Imageable(stage.GetPrimAtPath("/World/Site/Added/ladder"))
    assert image.ComputeVisibility() == "invisible"
    # the page lists the dirt in the added group, so that group's master switch turns the dirt off too
    assert [str(t) for t in binding.GetTargets()] == ["/World/Looks/slab"]
    VW.apply_kinds(stage, row, {"group:added": True, "worker": True, "dirt": False})
    assert session.GetAttributeAtPath("/World/Site/Added.visibility").default == "inherited"     # explicit both ways
    assert image.ComputeVisibility() == "inherited" and stage.GetRootLayer().ExportToString() == root
    assert [str(t) for t in binding.GetTargets()] == ["/World/Looks/slab"]
    with pytest.raises(KeyError):                                  # refused before any edit
        VW.apply_kinds(stage, row, {"worker": False, "nothing": True})
    assert UsdGeom.Imageable(stage.GetPrimAtPath("/World/Site/Browser/worker")).ComputeVisibility() == "inherited"
    with pytest.raises(KeyError):                                  # an M2 row has no dirt
        VW.apply_kinds(stage, VW.row_of("c000_d00", "y/stage.usdc", "Sahne 2", None), {"dirt": True})


def test_apply_look_session_layer():
    stage, row = site_stage(), row_of_site()
    root = stage.GetRootLayer().ExportToString()
    vset = stage.GetPrimAtPath("/World/Looks").GetVariantSets().GetVariantSet("look")
    VW.apply_look(stage, row, "realistic")
    assert vset.GetVariantSelection() == "realistic" and stage.GetRootLayer().ExportToString() == root
    assert "realistic" in stage.GetSessionLayer().ExportToString()
    with pytest.raises(ValueError):
        VW.apply_look(stage, row, "sepia")


# Isaac's side through stand-ins

class App:
    """Isaac's app: update() logs "update", or with a stage what the first update sees there: ("update", the look's
    selection, the ladder's computed visibility)."""
    def __init__(self, log, stage=None):
        self.log, self.stage = log, stage

    def update(self):
        if self.stage is None:
            self.log.append("update")
            return
        vset = self.stage.GetPrimAtPath("/World/Looks").GetVariantSets().GetVariantSet("look")
        ladder = UsdGeom.Imageable(self.stage.GetPrimAtPath("/World/Site/Added/ladder")).ComputeVisibility()
        self.log.append(("update", vset.GetVariantSelection(), str(ladder)))


def stand_in_isaac(monkeypatch, log, stage):
    """open_scene gives stage; set_fixed_exposure and attach_view_product log their calls; a fake
    omni.replicator.core logs orchestrator steps."""
    monkeypatch.setattr(RF, "open_scene", lambda path, scene_id: log.append(("open", path, scene_id)) or stage)
    monkeypatch.setattr(A, "set_fixed_exposure", lambda prim: log.append(("exposure", str(prim.GetPath()))))

    class Annotator:
        def detach(self):
            log.append("detach")

        def get_data(self, do_array_copy=False):
            return {"data": np.full((4, 6, 4), 0.25, np.float16)}

    product = types.SimpleNamespace(path="/Render/ViewerRgb", destroy=lambda: log.append("destroy"))

    def attach(camera_path, resolution, option):
        log.append(("attach", camera_path, resolution, option["aa_op"]))
        return product, Annotator()

    monkeypatch.setattr(A, "attach_view_product", attach)
    core = types.ModuleType("omni.replicator.core")
    core.orchestrator = types.SimpleNamespace(step=lambda **kwargs: log.append(("step", kwargs)))
    omni, replicator = types.ModuleType("omni"), types.ModuleType("omni.replicator")
    omni.replicator, replicator.core = replicator, core
    for name, module in (("omni", omni), ("omni.replicator", replicator), ("omni.replicator.core", core)):
        monkeypatch.setitem(sys.modules, name, module)


def test_open_close_draw(monkeypatch, capsys):
    log, stage, row = [], site_stage(), row_of_site()
    stand_in_isaac(monkeypatch, log, stage)
    switches = {entry["key"]: entry["on"] for entry in row["kinds"]}
    opened = VW.open_draw(App(log, stage), row, "realistic", {**switches, "ladder": False})
    # the look and the switches are in the session layer before the first update (the look is never switched live)
    assert log[:2] == [("open", "x/stage.usdc", P.SCENE_ID), ("update", "realistic", "invisible")]
    assert log[2:] == [("exposure", VW.CAMERA_PATH), ("attach", VW.CAMERA_PATH, (VW.WIDTH, VW.HEIGHT), "rtxaa")]
    assert stage.GetPrimAtPath(VW.CAMERA_PATH).IsValid() and opened["stage"] is stage
    hdr = VW.render(opened, VW.START_POSE)
    assert hdr.shape == (4, 6, 4) and log[-1] == ("step", {"rt_subframes": 1, "delta_time": 0.0,
                                                           "wait_for_render": True})
    empty = {**opened, "annotator": types.SimpleNamespace(get_data=lambda do_array_copy=False: {
        "data": np.zeros((0, 6, 4), np.float16)})}
    assert VW.render(empty, VW.START_POSE) is None                   # an empty read
    VW.close_draw(opened)
    assert log[-2:] == ["detach", "destroy"]
    VW.close_draw(None)                                              # nothing open: nothing to do
    assert log[-2:] == ["detach", "destroy"]
    capsys.readouterr()
    VW.close_draw({"annotator": types.SimpleNamespace(), "product": types.SimpleNamespace(
        destroy=lambda: log.append("destroyed"))})                   # a failed detach still destroys the product
    assert log[-1] == "destroyed" and "detach failed" in capsys.readouterr().out


# the loop

def test_next_open():
    site, bare = row_of_site(), VW.row_of("c000_d00", "y/stage.usdc", "Sahne 2", None)
    plan = {"rows": [site, {**site, "label": "Sahne 2"}], "start": 1, "exposure": 0.6}
    taken = {"scene": None, "look": None}
    assert VW.next_open(plan, None, "", taken) == {"index": 1, "look": "realistic"}      # the realistic look first
    assert VW.next_open(plan, 1, "realistic", taken) is None
    assert VW.next_open(plan, 1, "realistic", {"scene": 1, "look": "realistic"}) is None
    assert VW.next_open(plan, 1, "realistic", {"scene": 0, "look": None}) == {"index": 0, "look": "realistic"}
    assert VW.next_open(plan, 1, "realistic", {"scene": None, "look": "browser"}) == {"index": 1, "look": "browser"}
    m2 = {"rows": [bare, bare], "start": 0, "exposure": 0.6}
    assert VW.next_open(m2, None, "", taken) == {"index": 0, "look": ""}
    assert VW.next_open(m2, 0, "", {"scene": 1, "look": None}) == {"index": 1, "look": ""}


def run_viewer(monkeypatch, plan: dict, steps: list, log: list) -> V.Shared:
    """viewer(App(log), plan) with stand-ins of the server, the opens, the live switches and the render; steps are
    called one per turn of the loop with (the Shared, now) before the loop takes its requests, None ending the run.
    Returns the Shared."""
    captured, steps = {}, iter(steps)

    def start_server(shared, page, address=(V.HOST, V.PORT)):
        captured["shared"] = shared
        return types.SimpleNamespace(shutdown=lambda: log.append("shutdown"),
                                     server_close=lambda: log.append("server_close"))

    def stop_requested(began):
        step = next(steps)
        if step is not None:
            step(captured["shared"], time.monotonic())
        return step is None

    monkeypatch.setattr(V, "start_server", start_server)
    monkeypatch.setattr(VW, "open_draw", lambda app, row, look, switches: log.append(
        ("open", row["label"], look, dict(switches))) or {"stage": "stage"})
    monkeypatch.setattr(VW, "close_draw", lambda opened: log.append(("close", opened is not None)))
    monkeypatch.setattr(VW, "apply_kinds", lambda stage, row, wanted: log.append(("live", dict(wanted))))
    monkeypatch.setattr(VW, "render", lambda opened, pose: np.full((4, 6, 4), 0.25, np.float32))
    monkeypatch.setattr(VW, "stop_requested", stop_requested)
    VW.viewer(App(log), plan)
    return captured["shared"]


def test_switches_survive_open(monkeypatch):
    log = []
    plan = {"rows": [row_of_site(), {**row_of_site(), "label": "Sahne 2"}], "exposure": 0.6, "start": 1}
    steps = [lambda s, now: s.frame(now, None),                                          # the first open
             lambda s, now: s.frame(now, None),                                          # a frame
             lambda s, now: (s.request("/kinds", {"key": "ladder", "on": False}, now),
                             s.frame(now, None)),                                        # a live switch
             lambda s, now: None,                                                        # no frame asked for
             lambda s, now: s.request("/look", {"look": "browser"}, now),               # the scene opens again
             lambda s, now: s.request("/scene", {"i": 0}, now),                         # another scene
             None]
    shared = run_viewer(monkeypatch, plan, steps, log)
    switches = {entry["key"]: entry["on"] for entry in KINDS}
    held = {**switches, "ladder": False}
    assert [entry for entry in log if entry[0] == "open"] == [("open", "Sahne 2", "realistic", switches),
                                                              ("open", "Sahne 2", "browser", held),
                                                              ("open", "Sahne 1", "browser", held)]
    assert [entry for entry in log if entry[0] == "live"] == [("live", held)]
    assert [entry for entry in log if entry[0] == "close"] == [("close", False), ("close", True), ("close", True),
                                                               ("close", True)]
    assert shared.frame_no == 2 and shared.scene == 0 and shared.look == "browser"
    assert shared.switches() == held and "shutdown" in log and "server_close" in log


def test_paused_viewer_keeps_kit_ticking(monkeypatch):
    # Kit's hang detector (120 s in Isaac's app) ends a process whose main loop stalls: while no frame is asked for,
    # the loop still calls app.update() every PUMP_SECONDS
    log = []
    monkeypatch.setattr(VW, "PUMP_SECONDS", 0.0)
    paused = lambda s, now: setattr(s, "last_frame", now - 2 * V.PAUSE_SECONDS)      # noqa: E731
    shared = run_viewer(monkeypatch, {"rows": [row_of_site()], "exposure": 0.6, "start": 0},
                        [lambda s, now: s.frame(now, None), paused, paused, None], log)
    opened = [i for i, entry in enumerate(log) if entry[0] == "open"]
    assert len(opened) == 1 and log[opened[0] + 1:].count("update") == 2 and shared.frame_no == 0
    assert VW.PUMP_SECONDS == 0.0 and 0 < V.PAUSE_SECONDS


def test_main_refuses_before_isaac(places, monkeypatch, capsys):
    monkeypatch.setattr(A, "run_session", lambda run, config=None: pytest.fail("Isaac was started"))
    assert VW.main(["--dataset", DATASET]) == 1                     # no frames.json
    assert capsys.readouterr().out.startswith("STOP: ")


def test_main_runs_the_viewer(places, monkeypatch):
    out, isx = places
    write_draw(isx, "c040_d02")
    write_frames(out, "m3", {"c040_d02": (40, 0.6)})
    calls = []
    monkeypatch.setattr(A, "run_session", lambda run, config=None: calls.append((run, config)) or 0)
    monkeypatch.setattr(sys, "argv", ["viewer.py", "--dataset", DATASET])
    assert VW.main(["--dataset", DATASET]) == 0
    assert calls[0][1] == A.launch_config(VW.WIDTH, VW.HEIGHT) and sys.argv == ["viewer.py"]
