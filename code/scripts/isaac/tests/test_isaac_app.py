"""Task 9: the Isaac launch helper (isaac_app), in the project environment without Isaac. M2's Task 1 adds the session
helper run_session and its refusal class."""
import json
import os
import sys
import tempfile
import types

import numpy as np
import pytest

import camera as C
import isaac_app
import isaac_app as A
from conftest import keep_temp_settings, raise_


def test_kit_args():
    args = A.kit_args("D:/isaac/kit")
    assert args[:2] == ["--portable-root", "D:/isaac/kit"]
    assert "--/exts/isaacsim.core.throttling/enable_async=false" in args and "--/rtx/hydra/supportMultiTickRate=false" in args
    assert "--/telemetry/enableAnonymousData=false" in args
    assert "--/persistent/app/viewport/Viewport/Viewport0/scene/cameras/visible=false" in args

def test_launch_config():
    cfg = A.launch_config()
    assert cfg["headless"] is True and cfg["anti_aliasing"] == 0 and (cfg["width"], cfg["height"]) == (1920, 1080)
    assert cfg["extra_args"] == A.kit_args()

def test_start_refuses_without_licence(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "EULA_RECORD", str(tmp_path / "none.json"))
    with pytest.raises(SystemExit):
        A.start()
    assert "isaacsim" not in sys.modules

@pytest.mark.parametrize("rec,ok", [({"accepted": False, "date": "d", "quote": "q"}, False),
                                    ({"accepted": True, "date": "2026-12-06", "quote": ""}, False),
                                    ({"accepted": True, "date": "2026-12-06", "quote": "Kabul ediyorum"}, True)])
def test_licence_record_must_be_explicit(tmp_path, rec, ok):
    p = tmp_path / "e.json"; p.write_text(json.dumps(rec))
    assert A.eula_accepted(str(p)) is ok


# Beyond the brief's tests: the order of the Kit arguments, launch overrides, unclear licence records, the launch path
# with a stand-in isaacsim, finish, the camera prim (usd-core's pxr) and the annotator wiring with stand-in Replicator.

def test_kit_args_keep_the_global_constraints_order():
    assert A.kit_args("X:/root") == ["--portable-root", "X:/root",
                                     "--/exts/isaacsim.core.throttling/enable_async=false",
                                     "--/rtx/hydra/supportMultiTickRate=false",
                                     "--/telemetry/enableAnonymousData=false",
                                     "--/persistent/app/viewport/Viewport/Viewport0/scene/cameras/visible=false"]
    assert A.kit_args()[:2] == ["--portable-root", "D:/isaac/kit"]


def test_launch_config_overrides():
    cfg = A.launch_config(renderer="MinimalRendering", minimal_shading_mode=4)
    assert (cfg["renderer"], cfg["minimal_shading_mode"], cfg["anti_aliasing"]) == ("MinimalRendering", 4, 0)
    assert A.launch_config(extra_args=A.kit_args() + ["--/x=1"])["extra_args"] == A.kit_args() + ["--/x=1"]
    assert (A.launch_config(640, 480)["width"], A.launch_config(640, 480)["height"]) == (640, 480)
    assert A.launch_config()["extra_args"] == A.kit_args()


@pytest.mark.parametrize("text", [None, "{", "[]", '{"accepted": 1, "date": "d", "quote": "q"}',
                                  '{"accepted": true, "date": "d"}', '{"accepted": true, "date": " ", "quote": "q"}'])
def test_unclear_licence_record_is_not_acceptance(tmp_path, text):
    p = tmp_path / "e.json"
    if text is not None:                          # None: no record at all
        p.write_text(text, encoding="utf-8")
    assert A.eula_accepted(str(p)) is False


def test_refusal_names_the_record_and_sets_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "EULA_RECORD", str(tmp_path / "none.json"))
    monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
    with pytest.raises(SystemExit) as refusal:
        A.start()
    assert "none.json" in str(refusal.value) and "OMNI_KIT_ACCEPT_EULA" not in os.environ


def test_start_launches_after_the_licence(tmp_path, monkeypatch):
    record = tmp_path / "e.json"
    record.write_text(json.dumps({"accepted": True, "date": "2026-12-06 18:04", "quote": "Kabul ediyorum"}),
                      encoding="utf-8")
    monkeypatch.setattr(A, "EULA_RECORD", str(record))
    # set, then delete: monkeypatch records the original state (unset included), and teardown restores it after
    # start() writes os.environ directly
    monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", "x")
    monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA")
    launched = []

    class StandInApp:
        def __init__(self, config):
            launched.append((config, os.environ.get("OMNI_KIT_ACCEPT_EULA")))

    isaacsim = types.ModuleType("isaacsim")
    isaacsim.SimulationApp = StandInApp
    monkeypatch.setitem(sys.modules, "isaacsim", isaacsim)
    assert isinstance(A.start(), StandInApp) and launched == [(A.launch_config(), "YES")]
    A.start({"headless": True})
    assert launched[-1] == ({"headless": True}, "YES")


def test_finish_updates_then_closes_with_the_exit_code():
    calls = []

    class StandInApp:
        def update(self):
            calls.append("update")

        def close(self, **kwargs):
            calls.append(("close", kwargs))

    A.finish(StandInApp())
    assert calls == ["update"] * 5 + [("close", {"exit_code": 0})]
    calls.clear()
    A.finish(StandInApp(), updates=2, exit_code=1)
    assert calls == ["update"] * 2 + [("close", {"exit_code": 1})]


def test_camera_lens_and_pose():
    from pxr import Gf, Usd, UsdGeom
    stage = Usd.Stage.CreateInMemory()
    cam = A.make_camera(stage)
    assert isinstance(cam, UsdGeom.Camera) and str(cam.GetPath()) == "/World/Cam"
    for name, value in C.usd_lens().items():
        attr = cam.GetPrim().GetAttribute(name)
        assert attr.HasAuthoredValue(), name
        if name == "clippingRange":
            assert attr.Get() == Gf.Vec2f(*value)
        elif isinstance(value, str):
            assert attr.Get() == value
        else:
            assert attr.Get() == pytest.approx(value, rel=1e-6)
    first = {"x": 1.0, "y": -2.0, "z": 0.5, "yaw_deg": 30.0, "pitch_deg": 10.0, "roll_deg": -5.0}
    second = {"x": 0.0, "y": 0.0, "z": 0.5, "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}
    for pose in (first, second):              # the camera moves per frame: still one op, holding the latest pose
        A.set_camera_pose(cam.GetPrim(), pose)
        xformable = UsdGeom.Xformable(cam.GetPrim())
        assert [op.GetOpName() for op in xformable.GetOrderedXformOps()] == ["xformOp:transform"]
        world = np.array(xformable.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        assert np.array_equal(world, C.usd_camera_matrix(pose))


RP_PATH = "/Render/RenderProduct_Replicator"


class StandInStage:
    """omni.usd's stage for the render product: GetPrimAtPath(RP_PATH) gives a prim that logs ("apply", schema, edit
    target) for ApplyAPI and ("set", name, value, edit target) for an attribute's Set into log; its applied schemas
    start as applied; Set stores the value and returns True, or for a name in refused stores nothing and returns False.
    Any other path gives an invalid prim. The edit target starts as "root"; GetSessionLayer() gives "session"."""
    def __init__(self, log, applied=(), refused=()):
        self.log, self.target, self.refused = log, "root", tuple(refused)
        self.applied, self.values = list(applied), {}

    def GetPrimAtPath(self, path):
        return StandInPrim(self, path == RP_PATH)

    def GetSessionLayer(self):
        return "session"

    def GetEditTarget(self):
        return self.target

    def SetEditTarget(self, target):
        self.target = target


class StandInPrim:
    def __init__(self, stage, valid):
        self.stage, self.valid = stage, valid

    def IsValid(self):
        return self.valid

    def GetAppliedSchemas(self):
        return list(self.stage.applied)

    def ApplyAPI(self, schema):
        self.stage.log.append(("apply", schema, self.stage.target))
        self.stage.applied.append(schema)
        return True

    def GetAttribute(self, name):
        stage = self.stage

        class Attribute:
            def Set(self, value):
                stage.log.append(("set", name, value, stage.target))
                if name in stage.refused:
                    return False
                stage.values[name] = value
                return True

            def Get(self):
                return stage.values.get(name)

        return Attribute()


def stand_in_carb(monkeypatch, values):
    """Install a stand-in carb.settings whose get_settings().get(key) reads values."""
    carb, settings = types.ModuleType("carb"), types.ModuleType("carb.settings")
    settings.get_settings = lambda: types.SimpleNamespace(get=values.get)
    carb.settings = settings
    monkeypatch.setitem(sys.modules, "carb", carb)
    monkeypatch.setitem(sys.modules, "carb.settings", settings)


def stand_in_replicator(monkeypatch, log, data, stage=None):
    """Install a stand-in omni.replicator.core and omni.usd in sys.modules: create.render_product(camera, resolution)
    logs ("rp", camera, resolution) and returns a render product whose path is RP_PATH;
    AnnotatorRegistry.get_annotator(name, init_params) returns an annotator that logs ("get", name, init_params),
    ("attach", name, rp) and ("data", name, do_array_copy) and whose get_data returns data[name];
    orchestrator.step(**kwargs) logs ("step", kwargs); omni.usd.get_context().get_stage() gives stage (a new
    StandInStage(log) when None), which is returned."""
    stage = StandInStage(log) if stage is None else stage
    rp = types.SimpleNamespace(path=RP_PATH)

    class Annotator:
        def __init__(self, name):
            self.name = name

        def attach(self, rp):
            log.append(("attach", self.name, rp))

        def get_data(self, do_array_copy=False):
            log.append(("data", self.name, do_array_copy))
            return data[self.name]

    def get_annotator(name, init_params=None):
        log.append(("get", name, init_params))
        return Annotator(name)

    core = types.ModuleType("omni.replicator.core")
    core.create = types.SimpleNamespace(render_product=lambda camera, resolution: log.append(("rp", camera,
                                                                                              resolution)) or rp)
    core.AnnotatorRegistry = types.SimpleNamespace(get_annotator=get_annotator)
    core.orchestrator = types.SimpleNamespace(step=lambda **kwargs: log.append(("step", kwargs)))
    omni, replicator = types.ModuleType("omni"), types.ModuleType("omni.replicator")
    usd = types.ModuleType("omni.usd")
    usd.get_context = lambda: types.SimpleNamespace(get_stage=lambda: stage)
    omni.replicator, replicator.core, omni.usd = replicator, core, usd
    for name, module in (("omni", omni), ("omni.replicator", replicator), ("omni.replicator.core", core),
                         ("omni.usd", usd)):
        monkeypatch.setitem(sys.modules, name, module)
    return stage


def annotator_data(instance_name, rgb_shape=(2, 3, 4)):
    """What the four annotators return for a 2 x 3 image, as Replicator's legacy get_data structure gives it."""
    return {"rgb": np.zeros(rgb_shape, np.uint8),
            "semantic_segmentation": {"data": np.zeros((2, 3), np.uint32),
                                      "info": {"idToLabels": {"0": {"class": "BACKGROUND"}}}},
            instance_name: {"data": np.ones((2, 3), np.uint32),
                            "info": {"idToLabels": {"1": "/World/A"}, "idToSemantics": {"1": {"class": "slab"}}}},
            "distance_to_image_plane": np.full((2, 3), np.inf, np.float32)}


def test_annotators_and_capture(monkeypatch):
    log = []
    stand_in_replicator(monkeypatch, log, annotator_data("instance_segmentation"))
    rp, annotators = A.attach_annotators("/World/Cam", (3, 2))
    assert rp.path == RP_PATH and set(annotators) == {"rgba", "sem", "inst", "depth"}
    assert ("rp", "/World/Cam", (3, 2)) in log
    got = {entry[1]: entry[2] for entry in log if entry[0] == "get"}
    assert got == {"rgb": None, "semantic_segmentation": {"colorize": False, "semanticTypes": ["class"]},
                   "instance_segmentation": {"colorize": False}, "distance_to_image_plane": None}
    assert sorted(entry[1] for entry in log if entry[0] == "attach" and entry[2] is rp) == sorted(got)
    log.clear()
    out = A.capture(annotators, rt_subframes=4)
    assert log[0] == ("step", {"rt_subframes": 4, "delta_time": 0.0, "wait_for_render": True})
    assert all(entry[2] is True for entry in log[1:]) and len(log) == 5      # every array is copied
    assert set(out) == {"rgba", "sem", "inst", "depth"}
    assert out["rgba"].shape == (2, 3, 4) and out["rgba"].dtype == np.uint8
    assert out["sem"][0].dtype == np.uint32 and out["sem"][1] == {"0": {"class": "BACKGROUND"}}
    assert out["inst"][0].dtype == np.uint32 and out["inst"][1] == {"1": "/World/A"}
    assert out["depth"].shape == (2, 3) and out["depth"].dtype == np.float32


def test_instance_annotator_is_read_at_call_time(monkeypatch):
    log = []
    stand_in_replicator(monkeypatch, log, annotator_data("instance_id_segmentation"))
    monkeypatch.setattr(A, "INSTANCE_ANNOTATOR", "instance_id_segmentation")
    _, annotators = A.attach_annotators("/World/Cam")
    assert ("get", "instance_id_segmentation", {"colorize": False}) in log and ("rp", "/World/Cam", (1920, 1080)) in log
    assert A.capture(annotators)["inst"][1] == {"1": "/World/A"}


@pytest.mark.parametrize("rgb_shape", [(2, 3, 3), (3, 3, 4)])
def test_capture_refuses_unexpected_arrays(monkeypatch, rgb_shape):
    stand_in_replicator(monkeypatch, [], annotator_data("instance_segmentation", rgb_shape))
    _, annotators = A.attach_annotators("/World/Cam", (3, 2))
    with pytest.raises(RuntimeError, match="rgb"):
        A.capture(annotators)


def test_post_aa_constants_are_isaac_camera_sensors():
    # Isaac Sim 6.2's CameraSensor (isaacsim.sensors.experimental.rtx impl/camera_sensor.py) uses these three values
    assert (A.AA_SCHEMA, A.AA_ATTR, A.AA_OFF) == ("OmniRtxPostDebugSettingsAPI_1", "omni:rtx:post:aa:op", "none")


def test_post_aa_limited_ops_constant():
    # the limited-ops flag of the same schema (Kit's omni.usd.schema.render_settings.rtx: bool, fallback true); while
    # it is true, RTX does not honour the op "none" (Task 9 fix round 2, probes 1 to 3)
    assert A.AA_LIMITED_OPS == "omni:rtx:post:aa:limitedOps"


@pytest.mark.parametrize("applied", [(), ("OmniRtxPostDebugSettingsAPI_1",)])
def test_attach_annotators_turns_post_aa_off_before_attaching(monkeypatch, applied):
    log = []
    stage = stand_in_replicator(monkeypatch, log, annotator_data("instance_segmentation"), StandInStage(log, applied))
    A.attach_annotators("/World/Cam", (3, 2))
    authored = [entry for entry in log if entry[0] in ("apply", "set")]
    assert authored == ([] if applied else [("apply", A.AA_SCHEMA, "session")]) + [
        ("set", "omni:rtx:post:aa:op", "none", "session"), ("set", "omni:rtx:post:aa:limitedOps", False, "session")]
    assert authored[-1][2] is False                                            # the bool False, not 0
    first_attach = min(i for i, entry in enumerate(log) if entry[0] == "attach")
    assert all(log.index(entry) < first_attach for entry in authored)          # before any annotator is attached
    assert log.index(("rp", "/World/Cam", (3, 2))) < log.index(authored[0])   # on the render product just made
    assert stage.applied.count(A.AA_SCHEMA) == 1
    assert stage.values == {"omni:rtx:post:aa:op": "none", "omni:rtx:post:aa:limitedOps": False}
    assert stage.target == "root"                                             # the edit target is put back


@pytest.mark.parametrize("refused", [("omni:rtx:post:aa:op",), ("omni:rtx:post:aa:limitedOps",),
                                     ("omni:rtx:post:aa:op", "omni:rtx:post:aa:limitedOps")])
def test_attach_annotators_stops_when_post_aa_cannot_be_set(monkeypatch, refused):
    log = []
    stage = stand_in_replicator(monkeypatch, log, annotator_data("instance_segmentation"),
                                StandInStage(log, refused=refused))
    with pytest.raises(RuntimeError, match=RP_PATH) as refusal:
        A.attach_annotators("/World/Cam", (3, 2))
    named = [name for name in ("omni:rtx:post:aa:op", "omni:rtx:post:aa:limitedOps") if name in str(refusal.value)]
    assert named == list(refused)                     # the error names each property that could not be set, only those
    assert not [entry for entry in log if entry[0] == "attach"] and stage.target == "root"


CARB = {"/rtx/rendermode": "RealTimePathTracing", "/rtx/post/aa/op": 3, "/rtx/post/dlss/execMode": 0}


def test_require_render_settings_returns_the_reading_when_post_aa_is_off(monkeypatch):
    stage = stand_in_replicator(monkeypatch, [], {})
    stand_in_carb(monkeypatch, CARB)
    stage.values.update({A.AA_ATTR: "none", A.AA_LIMITED_OPS: False})
    rp = types.SimpleNamespace(path=RP_PATH)
    reading = {"carb": CARB, "render_product": {"path": RP_PATH, "omni:rtx:post:aa:op": "none",
                                                "omni:rtx:post:aa:limitedOps": False}}
    assert A.require_render_settings(rp) == reading and A.render_settings(rp) == reading


@pytest.mark.parametrize("value", ["dlss", "taa", "fxaa", "rtxaa", "", None])
def test_require_render_settings_refuses_any_other_value(monkeypatch, value):
    stage = stand_in_replicator(monkeypatch, [], {})
    stand_in_carb(monkeypatch, CARB)
    stage.values[A.AA_LIMITED_OPS] = False        # only the op is wrong
    if value is not None:                         # None: the property was never authored
        stage.values[A.AA_ATTR] = value
    rp = types.SimpleNamespace(path=RP_PATH)
    with pytest.raises(RuntimeError) as refusal:
        A.require_render_settings(rp)
    assert RP_PATH in str(refusal.value) and f"omni:rtx:post:aa:op reads {value!r}" in str(refusal.value)
    assert type(refusal.value) is A.Refusal and refusal.value.key is None        # a STOP line, not a traceback
    assert A.render_settings(rp) == {"carb": CARB, "render_product": {"path": RP_PATH, "omni:rtx:post:aa:op": value,
                                                                      "omni:rtx:post:aa:limitedOps": False}}


@pytest.mark.parametrize("value", [True, None])
def test_require_render_settings_refuses_limited_ops_unless_false(monkeypatch, value):
    stage = stand_in_replicator(monkeypatch, [], {})
    stand_in_carb(monkeypatch, CARB)
    stage.values[A.AA_ATTR] = "none"              # only limitedOps is wrong: RTX would not honour "none"
    if value is not None:                         # None: the property was never authored, so there is no reading
        stage.values[A.AA_LIMITED_OPS] = value
    rp = types.SimpleNamespace(path=RP_PATH)
    with pytest.raises(RuntimeError) as refusal:
        A.require_render_settings(rp)
    assert RP_PATH in str(refusal.value) and f"omni:rtx:post:aa:limitedOps reads {value!r}" in str(refusal.value)
    assert type(refusal.value) is A.Refusal and refusal.value.key is None
    assert A.render_settings(rp)["render_product"] == {"path": RP_PATH, "omni:rtx:post:aa:op": "none",
                                                       "omni:rtx:post:aa:limitedOps": value}


def test_render_settings_of_a_missing_prim(monkeypatch):
    stand_in_replicator(monkeypatch, [], {})
    stand_in_carb(monkeypatch, CARB)
    rp = types.SimpleNamespace(path="/Render/Elsewhere")
    assert A.render_settings(rp)["render_product"] == {"path": "/Render/Elsewhere", "omni:rtx:post:aa:op": None,
                                                       "omni:rtx:post:aa:limitedOps": None}
    with pytest.raises(RuntimeError, match="/Render/Elsewhere"):
        A.require_render_settings(rp)


def test_effective_render_settings(monkeypatch):
    values = {"/rtx/rendermode": "RealTimePathTracing", "/rtx/post/aa/op": 0, "/rtx/post/dlss/execMode": 0,
              "/rtx/other": 1}
    carb, settings = types.ModuleType("carb"), types.ModuleType("carb.settings")
    settings.get_settings = lambda: types.SimpleNamespace(get=values.get)
    carb.settings = settings
    monkeypatch.setitem(sys.modules, "carb", carb)
    monkeypatch.setitem(sys.modules, "carb.settings", settings)
    assert A.effective_render_settings() == {"/rtx/rendermode": "RealTimePathTracing", "/rtx/post/aa/op": 0,
                                             "/rtx/post/dlss/execMode": 0}


def test_say_prints_one_line_and_flushes(monkeypatch):
    calls = []

    class Out:
        def write(self, text):
            calls.append(("write", text))

        def flush(self):
            calls.append("flush")

    monkeypatch.setattr(sys, "stdout", Out())
    A.say("STARTED after 8.51 s")
    assert calls == [("write", "STARTED after 8.51 s"), ("write", "\n"), "flush"]


def test_seconds_since_a_perf_counter_value(monkeypatch):
    monkeypatch.setattr(A, "time", types.SimpleNamespace(perf_counter=lambda: 12.3456))
    assert A.seconds(10.0) == 2.35 and A.seconds(12.3456) == 0.0 and A.seconds(12.34) == 0.01


# M2 Task 1: the session helper run_session.

START = A.start                                                    # isaac_app's own, before any stand-in


def stand_in_session(monkeypatch, calls):
    """Stand-ins for isaac_app.start and isaac_app.finish that append ("start", config, TMP, TEMP, tempfile.tempdir)
    and ("finish", app, exit_code) to calls; start gives the app "app". TMP, TEMP and tempfile.tempdir are recorded
    first (keep_temp_settings), so that the teardown restores them."""
    keep_temp_settings(monkeypatch)
    monkeypatch.setattr(isaac_app, "start", lambda config=None: calls.append(
        ("start", config, os.environ.get("TMP"), os.environ.get("TEMP"), tempfile.tempdir)) or "app")
    monkeypatch.setattr(isaac_app, "finish", lambda app, updates=5, exit_code=0: calls.append(
        ("finish", app, exit_code)))

def test_run_session_exit_codes(monkeypatch, capsys):
    # stand-ins for isaac_app.start and isaac_app.finish record their calls; finish receives the exit code;
    # monkeypatch.setenv("TMP", ...), setenv("TEMP", ...) and setattr(tempfile, "tempdir", ...) first, so that the
    # teardown restores them
    calls = []
    stand_in_session(monkeypatch, calls)
    assert isaac_app.run_session(lambda app: None) == 0
    assert isaac_app.run_session(lambda app: raise_(isaac_app.Refusal("no frames", key="c000_f0003"))) == 1
    assert "STOP c000_f0003: no frames" in capsys.readouterr().out
    assert isaac_app.run_session(lambda app: raise_(RuntimeError("boom"))) == 1     # the traceback is printed
    assert os.environ["TMP"] == os.environ["TEMP"] == "D:/isaac/tmp" and tempfile.gettempdir() == "D:/isaac/tmp"
    captured = capsys.readouterr()
    assert captured.out == "" and "Traceback" in captured.err and "RuntimeError: boom" in captured.err
    started = ("start", None, "D:/isaac/tmp", "D:/isaac/tmp", "D:/isaac/tmp")      # the temp places are set before start
    assert calls == [started, ("finish", "app", 0), started, ("finish", "app", 1), started, ("finish", "app", 1)]

def test_licence_gate_skips_finish(tmp_path, monkeypatch):
    # a start stand-in that raises SystemExit: run_session raises SystemExit and finish is not called
    calls = []
    stand_in_session(monkeypatch, calls)
    monkeypatch.setattr(isaac_app, "start", lambda config=None: raise_(SystemExit("the licence is not accepted")))
    with pytest.raises(SystemExit, match="licence"):
        isaac_app.run_session(lambda app: calls.append(("run", app)))
    assert calls == []
    monkeypatch.setattr(isaac_app, "start", START)                  # the real gate, without a licence record
    monkeypatch.setattr(isaac_app, "EULA_RECORD", str(tmp_path / "none.json"))
    with pytest.raises(SystemExit, match="licence"):
        isaac_app.run_session(lambda app: calls.append(("run", app)))
    assert calls == [] and "isaacsim" not in sys.modules


# Beyond the brief's list: run receives the app, the config reaches start, a refusal without a key, the STOP line as
# one printed line, and the class of a refusal.

def test_run_session_passes_the_app_and_the_config(monkeypatch, capsys):
    calls = []
    stand_in_session(monkeypatch, calls)
    assert isaac_app.run_session(lambda app: calls.append(("run", app)), {"headless": True}) == 0
    assert [call[:2] for call in calls] == [("start", {"headless": True}), ("run", "app"), ("finish", "app")]
    assert isaac_app.run_session(lambda app: raise_(isaac_app.Refusal("nothing was rendered"))) == 1
    assert capsys.readouterr() == ("STOP: nothing was rendered\n", "")

def test_refusal_and_stop_line():
    refusal = A.Refusal("why", "c000_f0002")
    assert isinstance(refusal, RuntimeError) and not isinstance(refusal, SystemExit)
    assert (refusal.key, refusal.reason, str(refusal)) == ("c000_f0002", "why", "why")
    assert A.Refusal("why").key is None and A.Refusal("why", key=None).key is None
    assert A.stop_line("c000_f0001", "the frame equals the previous one") == \
        "STOP c000_f0001: the frame equals the previous one"
    assert A.stop_line(None, "open_stage could not open x") == "STOP: open_stage could not open x"


# M2 Task 12: the rgb product beside the label and depth product, its settings, the camera's fixed exposure and the
# capture of both products in one step.

RGB_PATH = "/Render/OmniverseKit/HydraTextures/RgbHdr"
CAMERA = "/World/Cam"
# the attributes that the rgb product carries, written out here (not taken from isaac_app) so that a misspelt name in
# the module fails
COMMON_VALUES = ("omni:rtx:post:aa:op", "omni:rtx:post:aa:limitedOps", "omni:rtx:rendermode",
                 "omni:rtx:background:source:type", "omni:rtx:background:source:color")
PT_VALUES = ("omni:rtx:pt:samplesPerPixel", "omni:rtx:pt:samplesPerIteration", "omni:rtx:pt:denoising:enabled")
EXPOSURE = {"exposure": 0.0, "exposure:fStop": 1.0, "exposure:time": 1.0, "exposure:iso": 100.0,
            "exposure:responsivity": 1.0, "omni:rtx:autoExposure:enabled": False}


def rgb_values(option: dict) -> dict:
    """The values that the rgb product must carry for option: its anti-aliasing op and limitedOps, its render mode, the
    black background and, for a path-traced option, its samples (per pixel and per iteration) and the denoiser on, or
    off when the option says "pt_denoiser": False."""
    values = dict(zip(COMMON_VALUES, (option["aa_op"], option["limited_ops"], option["render_mode"], "color",
                                      (0.0, 0.0, 0.0))))
    if option["pt_spp"] is not None:
        values.update(zip(PT_VALUES, (option["pt_spp"], option["pt_spp"], option.get("pt_denoiser", True))))
    return values


class Scene:
    """omni.usd's stage for two render products and their camera: prims at RP_PATH (the label and depth product),
    RGB_PATH and CAMERA, any other path giving an invalid prim. Each prim keeps its applied schemas (applied[path], as
    given) and its values (values[path]); a product's camera relationship targets CAMERA. ApplyAPI logs ("apply", path,
    schema, edit target) and Set logs ("set", path, name, value, edit target); Set stores the value and returns True,
    or for a name in refused stores nothing and returns False. The edit target starts as "root"; GetSessionLayer()
    gives "session"."""
    def __init__(self, log, applied=None, refused=()):
        self.log, self.target, self.refused = log, "root", set(refused)
        self.applied = {path: list((applied or {}).get(path, ())) for path in (RP_PATH, RGB_PATH, CAMERA)}
        self.values = {path: {} for path in self.applied}

    def GetPrimAtPath(self, path):
        return ScenePrim(self, str(path))

    def GetSessionLayer(self):
        return "session"

    def GetEditTarget(self):
        return self.target

    def SetEditTarget(self, target):
        self.target = target


class ScenePrim:
    def __init__(self, scene, path):
        self.scene, self.path = scene, path

    def IsValid(self):
        return self.path in self.scene.values

    def GetStage(self):
        return self.scene

    def GetPath(self):
        return self.path

    def GetAppliedSchemas(self):
        return list(self.scene.applied[self.path])

    def ApplyAPI(self, schema):
        self.scene.log.append(("apply", self.path, schema, self.scene.target))
        self.scene.applied[self.path].append(schema)
        return True

    def GetAttribute(self, name):
        scene, path = self.scene, self.path

        class Attribute:
            def Set(self, value):
                scene.log.append(("set", path, name, value, scene.target))
                if name in scene.refused:
                    return False
                scene.values[path][name] = value
                return True

            def Get(self):
                return scene.values[path].get(name)

        return Attribute()

    def GetRelationship(self, name):
        targets = [CAMERA] if name == "camera" and self.path in (RP_PATH, RGB_PATH) else []
        return types.SimpleNamespace(GetTargets=lambda: list(targets))


def stand_in_two_products(monkeypatch, log, scene, data=None, rgb_path=RGB_PATH, attach_fails=False):
    """Stand-ins for omni.replicator.core, omni.usd and carb.settings: create.render_product(camera, resolution,
    force_new, name) logs ("rp", camera, resolution, force_new, name) and returns a product at rgb_path whose destroy()
    logs ("destroy", rgb_path); AnnotatorRegistry.get_annotator(name, init_params) returns an annotator that logs
    ("get", name, init_params), ("attach", name, product path) and ("data", name, do_array_copy) and whose get_data
    returns data[name] (with attach_fails, attach logs and then raises RuntimeError); orchestrator.step(**kwargs) logs
    ("step", kwargs); omni.usd.get_context() gives scene as its stage and logs "accumulation reset" for
    reset_renderer_accumulation(); carb's settings log ("carb", key, value) for set."""
    data = {} if data is None else data

    class Annotator:
        def __init__(self, name):
            self.name = name

        def attach(self, rp):
            log.append(("attach", self.name, rp.path))
            if attach_fails:
                raise RuntimeError(f"{self.name} could not be attached to {rp.path}")

        def get_data(self, do_array_copy=False):
            log.append(("data", self.name, do_array_copy))
            return data[self.name]

    def get_annotator(name, init_params=None):
        log.append(("get", name, init_params))
        return Annotator(name)

    def render_product(camera, resolution, force_new=False, name=None):
        log.append(("rp", camera, resolution, force_new, name))
        return types.SimpleNamespace(path=rgb_path, destroy=lambda: log.append(("destroy", rgb_path)))

    core = types.ModuleType("omni.replicator.core")
    core.create = types.SimpleNamespace(render_product=render_product)
    core.AnnotatorRegistry = types.SimpleNamespace(get_annotator=get_annotator)
    core.orchestrator = types.SimpleNamespace(step=lambda **kwargs: log.append(("step", kwargs)))
    omni, replicator, usd = types.ModuleType("omni"), types.ModuleType("omni.replicator"), types.ModuleType("omni.usd")
    usd.get_context = lambda: types.SimpleNamespace(
        get_stage=lambda: scene, reset_renderer_accumulation=lambda: log.append("accumulation reset"))
    omni.replicator, replicator.core, omni.usd = replicator, core, usd
    carb, settings = types.ModuleType("carb"), types.ModuleType("carb.settings")
    settings.get_settings = lambda: types.SimpleNamespace(get=lambda key: None,
                                                          set=lambda key, value: log.append(("carb", key, value)))
    carb.settings = settings
    for name, module in (("omni", omni), ("omni.replicator", replicator), ("omni.replicator.core", core),
                         ("omni.usd", usd), ("carb", carb), ("carb.settings", settings)):
        monkeypatch.setitem(sys.modules, name, module)


LABEL_PRODUCT = types.SimpleNamespace(path=RP_PATH)


def test_rgb_options_are_the_three_options_of_the_look_probe():
    # the real-time product with M1's settings (rt_subframes 1, 8 and 32), DLAA with 8 subframes and a DLSS reset
    # before each step, and path tracing with 64 samples per pixel and the denoiser on; the real-time render mode is the
    # name that SimulationApp gives carb's /rtx/rendermode, which Kit copies onto each render product
    assert A.RGB_OPTIONS == {
        "realtime": {"render_mode": "RealTimePathTracing", "aa_op": "none", "limited_ops": False, "pt_spp": None,
                     "rt_subframes": (1, 8, 32), "dlss_reset": False},
        "dlaa": {"render_mode": "RealTimePathTracing", "aa_op": "rtxaa", "limited_ops": False, "pt_spp": None,
                 "rt_subframes": (8,), "dlss_reset": True},
        "pathtracing": {"render_mode": "PathTracing", "aa_op": "none", "limited_ops": False, "pt_spp": 64,
                        "rt_subframes": (1,), "dlss_reset": True}}
    assert A.RESOLUTION == (1920, 1080) and A.RGB_PRODUCT_NAME == "RgbHdr" and A.HDR_ANNOTATOR == "HdrColor"
    # RGB_PRODUCT is unset until the probe's first run chooses, then an option with one of its subframe counts
    chosen = A.RGB_PRODUCT
    assert chosen is None or (set(chosen) == {"option", "rt_subframes"} and chosen["option"] in A.RGB_OPTIONS
                              and chosen["rt_subframes"] in A.RGB_OPTIONS[chosen["option"]]["rt_subframes"])


@pytest.mark.parametrize("name", ["realtime", "dlaa", "pathtracing"])
def test_attach_rgb_product_makes_a_second_product_and_returns_both_paths(monkeypatch, name):
    log = []
    scene = Scene(log)
    stand_in_two_products(monkeypatch, log, scene)
    option = A.RGB_OPTIONS[name]
    product, annotator, product_paths = A.attach_rgb_product(CAMERA, option, LABEL_PRODUCT)
    assert product.path == RGB_PATH and product_paths == {"label": RP_PATH, "rgb": RGB_PATH}
    assert log[0] == ("rp", CAMERA, (1920, 1080), True, "RgbHdr")       # a new product named RgbHdr, 1920 x 1080
    assert log[-2:] == [("get", "HdrColor", None), ("attach", "HdrColor", RGB_PATH)]
    assert annotator.name == "HdrColor"
    # every setting goes onto the rgb product, in the session layer, before the annotator is attached
    authored = [entry for entry in log if entry[0] in ("apply", "set")]
    assert authored and all(entry[1] == RGB_PATH and entry[-1] == "session" for entry in authored)
    assert log.index(authored[-1]) < log.index(("get", "HdrColor", None))
    assert scene.values[RGB_PATH] == rgb_values(option)
    assert scene.values[RP_PATH] == {} and scene.values[CAMERA] == {}       # the label product and camera untouched
    schemas = ["OmniRtxPostDebugSettingsAPI_1", "OmniRtxSettingsCommonAPI_1"]
    if option["pt_spp"] is not None:
        schemas += ["OmniRtxSettingsPtAPI_1", "OmniRtxSettingsPtAdvancedAPI_1"]
    assert scene.applied[RGB_PATH] == schemas and scene.target == "root"   # the edit target is put back


def test_attach_rgb_product_applies_only_missing_schemas(monkeypatch):
    log = []
    present = ("OmniRtxPostDebugSettingsAPI_1", "OmniRtxSettingsCommonAPI_1", "OmniRtxSettingsPtAPI_1",
               "OmniRtxSettingsPtAdvancedAPI_1")
    scene = Scene(log, applied={RGB_PATH: present})
    stand_in_two_products(monkeypatch, log, scene)
    A.attach_rgb_product(CAMERA, A.RGB_OPTIONS["pathtracing"], LABEL_PRODUCT)
    assert [entry for entry in log if entry[0] == "apply"] == []
    assert scene.values[RGB_PATH] == rgb_values(A.RGB_OPTIONS["pathtracing"])


def test_attach_rgb_product_refuses_the_label_products_path(monkeypatch):
    # Replicator handing back the label and depth product would put the rgb settings onto it: the paths are compared
    # before anything is authored
    log = []
    scene = Scene(log)
    stand_in_two_products(monkeypatch, log, scene, rgb_path=RP_PATH)
    with pytest.raises(A.Refusal, match=RP_PATH) as stop:
        A.attach_rgb_product(CAMERA, A.RGB_OPTIONS["dlaa"], LABEL_PRODUCT)
    assert stop.value.key is None
    assert [entry[0] for entry in log] == ["rp"] and scene.values[RP_PATH] == {}


@pytest.mark.parametrize("refused", [("omni:rtx:rendermode",), ("omni:rtx:background:source:color",),
                                     ("omni:rtx:pt:samplesPerPixel", "omni:rtx:post:aa:op")])
def test_attach_rgb_product_stops_when_a_setting_cannot_be_set(monkeypatch, refused):
    log = []
    scene = Scene(log, refused=refused)
    stand_in_two_products(monkeypatch, log, scene)
    with pytest.raises(RuntimeError, match=RGB_PATH) as stop:
        A.attach_rgb_product(CAMERA, A.RGB_OPTIONS["pathtracing"], LABEL_PRODUCT)
    assert type(stop.value) is RuntimeError                     # a fault of the session, with a traceback
    assert sorted(name for name in COMMON_VALUES + PT_VALUES if name in str(stop.value)) == sorted(refused)
    assert not [entry for entry in log if entry[0] in ("get", "attach")] and scene.target == "root"
    # the half-made product is destroyed before the error passes on, so that it does not stay behind and render
    assert log[-1] == ("destroy", RGB_PATH) and [entry[0] for entry in log].count("destroy") == 1


def test_attach_rgb_product_destroys_its_product_when_the_annotator_fails(monkeypatch):
    log = []
    scene = Scene(log)
    stand_in_two_products(monkeypatch, log, scene, attach_fails=True)
    with pytest.raises(RuntimeError, match="HdrColor could not be attached"):
        A.attach_rgb_product(CAMERA, A.RGB_OPTIONS["dlaa"], LABEL_PRODUCT)
    assert log[-2:] == [("attach", "HdrColor", RGB_PATH), ("destroy", RGB_PATH)]


def test_attach_rgb_product_with_the_denoiser_off(monkeypatch):
    # the look probe's diagnostic of its check 2: the path-tracing option with "pt_denoiser" False authors the
    # denoiser off (the bool False), and the reading requires it; no option of RGB_OPTIONS carries the key
    log = []
    scene = Scene(log)
    stand_in_two_products(monkeypatch, log, scene)
    option = {**A.RGB_OPTIONS["pathtracing"], "pt_denoiser": False}
    A.attach_rgb_product(CAMERA, option, LABEL_PRODUCT)
    assert scene.values[RGB_PATH]["omni:rtx:pt:denoising:enabled"] is False
    assert scene.values[RGB_PATH] == rgb_values(option)
    assert all("pt_denoiser" not in value for value in A.RGB_OPTIONS.values())
    scene.values[CAMERA].update(EXPOSURE)
    reading = A.require_rgb_settings(types.SimpleNamespace(path=RGB_PATH), option)
    assert reading["render_product"]["omni:rtx:pt:denoising:enabled"] is False
    with pytest.raises(A.Refusal, match="denoising:enabled reads False, not True"):
        A.require_rgb_settings(types.SimpleNamespace(path=RGB_PATH), A.RGB_OPTIONS["pathtracing"])


def test_set_fixed_exposure(monkeypatch):
    log = []
    scene = Scene(log)
    stand_in_two_products(monkeypatch, log, scene)
    A.set_fixed_exposure(scene.GetPrimAtPath(CAMERA))
    assert scene.values[CAMERA] == EXPOSURE and scene.applied[CAMERA] == ["OmniRtxCameraAutoExposureAPI_1"]
    assert all(entry[1] == CAMERA and entry[-1] == "session" for entry in log) and scene.target == "root"
    assert [entry[3] for entry in log if entry[2] == "omni:rtx:autoExposure:enabled"] == [False]   # the bool False
    log.clear()
    A.set_fixed_exposure(scene.GetPrimAtPath(CAMERA))           # the schema is there now: values only
    assert [entry[0] for entry in log] == ["set"] * len(EXPOSURE)
    with pytest.raises(RuntimeError, match="exposure:time"):
        A.set_fixed_exposure(Scene([], refused=("exposure:time",)).GetPrimAtPath(CAMERA))
    with pytest.raises(RuntimeError, match="/World/Other"):
        A.set_fixed_exposure(ScenePrim(scene, "/World/Other"))


def settled_scene(monkeypatch, option):
    """A Scene whose rgb product carries option's values and whose camera carries the fixed exposure."""
    scene = Scene([])
    stand_in_two_products(monkeypatch, [], scene)
    scene.values[RGB_PATH].update(rgb_values(option))
    scene.values[CAMERA].update(EXPOSURE)
    return scene


@pytest.mark.parametrize("name", ["realtime", "dlaa", "pathtracing"])
def test_require_rgb_settings_returns_the_reading(monkeypatch, name):
    option = A.RGB_OPTIONS[name]
    settled_scene(monkeypatch, option)
    reading = A.require_rgb_settings(types.SimpleNamespace(path=RGB_PATH), option)
    assert reading == {"path": RGB_PATH, "render_product": rgb_values(option), "camera": {"path": CAMERA, **EXPOSURE}}


@pytest.mark.parametrize("where,name,value", [
    (RGB_PATH, "omni:rtx:post:aa:op", "dlss"), (RGB_PATH, "omni:rtx:post:aa:limitedOps", True),
    (RGB_PATH, "omni:rtx:post:aa:limitedOps", 0),                  # 0 equals False in Python, yet is not the bool
    (RGB_PATH, "omni:rtx:rendermode", "RaytracedLighting"), (RGB_PATH, "omni:rtx:background:source:type", "domeLight"),
    (RGB_PATH, "omni:rtx:background:source:color", (0.0, 0.0, 0.1)), (RGB_PATH, "omni:rtx:pt:samplesPerPixel", 16),
    (RGB_PATH, "omni:rtx:pt:samplesPerIteration", 1), (RGB_PATH, "omni:rtx:pt:denoising:enabled", False),
    (CAMERA, "exposure:fStop", 5.0), (CAMERA, "exposure:time", 0.02), (CAMERA, "omni:rtx:autoExposure:enabled", True),
    (CAMERA, "exposure", None)])
def test_require_rgb_settings_refuses_any_other_value(monkeypatch, where, name, value):
    option = A.RGB_OPTIONS["pathtracing"]
    scene = settled_scene(monkeypatch, option)
    if value is None:                                  # None: the attribute was never authored
        del scene.values[where][name]
    else:
        scene.values[where][name] = value
    with pytest.raises(A.Refusal) as stop:
        A.require_rgb_settings(types.SimpleNamespace(path=RGB_PATH), option)
    assert stop.value.key is None and RGB_PATH in stop.value.reason
    assert f"{name} reads {value!r}" in stop.value.reason


def test_require_rgb_settings_reads_values_as_plain_python(monkeypatch):
    # pxr gives a colour as Gf.Vec3f; the reading holds a tuple of floats, so that report.json can hold it
    from pxr import Gf
    option = A.RGB_OPTIONS["realtime"]
    scene = settled_scene(monkeypatch, option)
    scene.values[RGB_PATH]["omni:rtx:background:source:color"] = Gf.Vec3f(0, 0, 0)
    reading = A.require_rgb_settings(types.SimpleNamespace(path=RGB_PATH), option)
    assert reading["render_product"]["omni:rtx:background:source:color"] == (0.0, 0.0, 0.0)
    assert type(reading["render_product"]["omni:rtx:background:source:color"]) is tuple
    json.dumps(reading)


def annotators_of(log, hdr):
    """The four label annotators and HdrColor from the stand-in registry of stand_in_two_products, whose get_data
    give annotator_data's arrays and hdr; the log of getting them is cleared."""
    rep = sys.modules["omni.replicator.core"]
    labels = {role: rep.AnnotatorRegistry.get_annotator(name) for role, (name, _) in A._annotator_names().items()}
    hdr_annotator = rep.AnnotatorRegistry.get_annotator("HdrColor")
    log.clear()
    return labels, hdr_annotator


def label_and_hdr(hdr):
    """What the four label annotators (annotator_data) and HdrColor (hdr, as Replicator's legacy get_data structure
    gives it) return."""
    return {**annotator_data("instance_segmentation"), "HdrColor": {"data": hdr, "info": {}}}


@pytest.mark.parametrize("dlss_reset", [False, True])
def test_capture_products_steps_once_and_reads_both_products(monkeypatch, dlss_reset):
    log = []
    hdr = np.arange(24, dtype=np.float16).reshape(2, 3, 4)
    stand_in_two_products(monkeypatch, log, Scene(log), data=label_and_hdr(hdr))
    labels, hdr_annotator = annotators_of(log, hdr)
    out = A.capture_products(labels, hdr_annotator, 8, dlss_reset)
    step = ("step", {"rt_subframes": 8, "delta_time": 0.0, "wait_for_render": True})
    resets = [("carb", "/rtx-transient/post/dlss/forceParamReset", True), "accumulation reset"] if dlss_reset else []
    assert log[:len(resets) + 1] == resets + [step]                    # the resets come right before the one step
    reads = log[len(resets) + 1:]
    assert sorted(entry[1] for entry in reads) == sorted(["rgb", "semantic_segmentation", "instance_segmentation",
                                                          "distance_to_image_plane", "HdrColor"])
    assert all(entry[0] == "data" and entry[2] is True for entry in reads)       # one step, every array copied
    assert set(out) == {"rgba", "sem", "inst", "depth", "hdr"}
    assert out["hdr"].dtype == np.float16 and np.array_equal(out["hdr"], hdr)
    assert out["sem"][1] == {"0": {"class": "BACKGROUND"}} and out["inst"][1] == {"1": "/World/A"}
    assert out["rgba"].shape == (2, 3, 4) and out["depth"].shape == (2, 3)


@pytest.mark.parametrize("hdr", [np.zeros((2, 3, 4), np.float32), np.zeros((2, 3, 3), np.float16),
                                 np.zeros((3, 3, 4), np.float16), np.zeros(24, np.float16)])
def test_capture_products_refuses_unexpected_hdr(monkeypatch, hdr):
    # HdrColor must be float16 (H, W, 4) of the label product's height and width (2 x 3 here)
    log = []
    stand_in_two_products(monkeypatch, log, Scene(log), data=label_and_hdr(hdr))
    labels, hdr_annotator = annotators_of(log, hdr)
    with pytest.raises(RuntimeError, match="HdrColor") as stop:
        A.capture_products(labels, hdr_annotator, 1, False)
    assert str(hdr.shape) in str(stop.value) and str(hdr.dtype) in str(stop.value)


# M3 Task 15: the viewer's render product, and a stop inside run(app).

@pytest.mark.parametrize("name", ["realtime", "dlaa", "pathtracing"])
def test_attach_view_product(monkeypatch, name):
    log = []
    scene = Scene(log)
    stand_in_two_products(monkeypatch, log, scene)
    option = A.RGB_OPTIONS[name]
    product, annotator = A.attach_view_product(CAMERA, (1280, 720), option)
    assert product.path == RGB_PATH and annotator.name == "HdrColor"
    assert log[0] == ("rp", CAMERA, (1280, 720), True, "ViewerRgb")
    assert log[-2:] == [("get", "HdrColor", None), ("attach", "HdrColor", RGB_PATH)]
    # the option's settings in the session layer, without the black background, so that the dome shows
    assert scene.values[RGB_PATH] == {name_: value for name_, value in rgb_values(option).items()
                                      if "background" not in name_}
    authored = [entry for entry in log if entry[0] in ("apply", "set")]
    assert authored and all(entry[1] == RGB_PATH and entry[-1] == "session" for entry in authored)
    assert scene.target == "root" and scene.values[RP_PATH] == {} and scene.values[CAMERA] == {}


def test_attach_view_product_destroys_its_product_on_a_failure(monkeypatch):
    log = []
    scene = Scene(log, refused=("omni:rtx:rendermode",))
    stand_in_two_products(monkeypatch, log, scene)
    with pytest.raises(RuntimeError, match="omni:rtx:rendermode"):
        A.attach_view_product(CAMERA, (1280, 720), A.RGB_OPTIONS["dlaa"])
    assert log[-1] == ("destroy", RGB_PATH) and not [entry for entry in log if entry[0] in ("get", "attach")]
    log.clear()
    stand_in_two_products(monkeypatch, log, Scene(log), attach_fails=True)
    with pytest.raises(RuntimeError, match="HdrColor could not be attached"):
        A.attach_view_product(CAMERA, (1280, 720), A.RGB_OPTIONS["dlaa"])
    assert log[-2:] == [("attach", "HdrColor", RGB_PATH), ("destroy", RGB_PATH)]


@pytest.mark.parametrize("error", [SystemExit("asked to stop"), KeyboardInterrupt()])
def test_run_session_interrupt(monkeypatch, capsys, error):
    # M2 minor 83: a SystemExit or KeyboardInterrupt inside run(app) prints a STOP line and finishes with exit code 1
    calls = []
    stand_in_session(monkeypatch, calls)
    assert isaac_app.run_session(lambda app: raise_(error)) == 1
    out = capsys.readouterr().out
    assert out.startswith("STOP: ") and type(error).__name__ in out and out.count("\n") == 1
    assert calls[-1] == ("finish", "app", 1)
