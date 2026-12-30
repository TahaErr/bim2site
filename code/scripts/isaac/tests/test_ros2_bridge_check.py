"""Final fix wave: ros2_bridge_check without Isaac Sim.

The two stops before start(), error_text, extension_path, library_check and run() run on stand-ins for Kit:
carb.settings, subprocess.run, isaacsim.core.experimental.utils.app and the app. Isaac Sim is never started, and
every record goes to pytest's tmp_path. Most timing lines are matched by pattern, so those tests hold whichever say
and seconds the script uses; the last test pins isaac_app's.
"""
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import types

import pytest

import isaac_app as A
import paths as P
import ros2_bridge_check as R
from conftest import ISAAC_DIR

BRIDGE_PATH, CORE_PATH = "D:/exts/isaacsim.ros2.bridge", "D:/exts/isaacsim.ros2.core"


def stand_in_carb(monkeypatch, fallback):
    """Install a stand-in carb.settings whose get_settings().get_as_bool(key) logs key and returns fallback; returns
    the log."""
    asked = []
    carb, settings = types.ModuleType("carb"), types.ModuleType("carb.settings")
    settings.get_settings = lambda: types.SimpleNamespace(get_as_bool=lambda key: asked.append(key) or fallback)
    carb.settings = settings
    monkeypatch.setitem(sys.modules, "carb", carb)
    monkeypatch.setitem(sys.modules, "carb.settings", settings)
    return asked


def stand_in_app_utils(monkeypatch, enabled, raises=None, returns=True):
    """Install a stand-in isaacsim.core.experimental.utils.app, with its parent packages, in sys.modules:
    enable_extension(name) logs name and raises raises (when given) or returns returns; is_extension_enabled(name) is
    name in enabled; get_extension_path(name) is enabled[name]. Returns the log of enable_extension."""
    log = []

    def enable_extension(name):
        log.append(name)
        if raises is not None:
            raise raises
        return returns

    app = types.ModuleType("isaacsim.core.experimental.utils.app")
    app.enable_extension = enable_extension
    app.is_extension_enabled = lambda name: name in enabled
    app.get_extension_path = lambda name: enabled[name]
    names = ("isaacsim", "isaacsim.core", "isaacsim.core.experimental", "isaacsim.core.experimental.utils")
    modules = [types.ModuleType(name) for name in names] + [app]
    for parent, child in zip(modules, modules[1:]):
        setattr(parent, child.__name__.rsplit(".", 1)[1], child)
    for module in modules:
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return log


class StandInApp:
    """The app: update() counts its calls."""

    def __init__(self):
        self.updates = 0

    def update(self):
        self.updates += 1


def stand_ins_for_run(tmp_path, monkeypatch):
    """OUT at tmp_path / "m0" / "ros2_check.json" (its folder made), EXTS at tmp_path / "exts" with the core's
    jazzy/lib folder, the installed isaacsim version "6.2.0.0", ROS_DISTRO jazzy, RMW_IMPLEMENTATION rmw_zenoh_cpp and
    ROS_DOMAIN_ID unset; library_check gives "the check's text" and logs its folder. Returns (OUT, the log)."""
    out = tmp_path / "m0" / "ros2_check.json"
    out.parent.mkdir()
    (tmp_path / "exts" / R.CORE / "jazzy" / "lib").mkdir(parents=True)
    monkeypatch.setattr(R, "OUT", str(out))
    monkeypatch.setattr(R, "EXTS", str(tmp_path / "exts"))
    monkeypatch.setattr(importlib.metadata, "version", lambda name: {"isaacsim": "6.2.0.0"}[name])
    monkeypatch.setenv("ROS_DISTRO", "jazzy")
    monkeypatch.setenv("RMW_IMPLEMENTATION", "rmw_zenoh_cpp")
    monkeypatch.setenv("ROS_DOMAIN_ID", "0")                    # set, then deleted: the teardown restores it
    monkeypatch.delenv("ROS_DOMAIN_ID")
    checked = []
    monkeypatch.setattr(R, "library_check", lambda core_dir: checked.append(core_dir) or "the check's text")
    return out, checked


def test_importing_ros2_bridge_check_loads_no_isaac_module():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import ros2_bridge_check; print(sorted(name for name in "
            "('carb', 'isaacsim', 'omni', 'pxr') if name in sys.modules))")
    r = subprocess.run([sys.executable, "-B", "-c", code, ISAAC_DIR], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout == "[]\n", r.stderr


def test_main_stops_before_start_when_the_record_exists(tmp_path, monkeypatch):
    assert R.RENAME.format(file=P.shown(R.OUT)) == ("rename work/out/isaac/m0/ros2_check.json to "
                                                    "ros2_check.<YYYYmmdd-HHMM>.json first")
    out = tmp_path / "m0" / "ros2_check.json"
    out.parent.mkdir()
    out.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(R, "OUT", str(out))
    monkeypatch.setattr(A, "start", lambda config=None: pytest.fail("Isaac Sim was started"))
    with pytest.raises(SystemExit) as stop:
        R.main()
    assert str(stop.value) == f"rename {out} to ros2_check.<YYYYmmdd-HHMM>.json first"
    assert out.read_text(encoding="utf-8") == "{}"


@pytest.mark.parametrize("present, missing", [((), "isaacsim.ros2.bridge and isaacsim.ros2.core"),
                                              (("isaacsim.ros2.bridge",), "isaacsim.ros2.core"),
                                              (("isaacsim.ros2.core",), "isaacsim.ros2.bridge")])
def test_main_stops_before_start_when_an_extension_folder_is_missing(tmp_path, monkeypatch, present, missing):
    exts = tmp_path / "exts"
    exts.mkdir()
    for name in present:
        (exts / name).mkdir()
    monkeypatch.setattr(R, "OUT", str(tmp_path / "m0" / "ros2_check.json"))
    monkeypatch.setattr(R, "EXTS", str(exts))
    monkeypatch.setattr(A, "start", lambda config=None: pytest.fail("Isaac Sim was started"))
    monkeypatch.setenv("RMW_IMPLEMENTATION", "x")               # set, then deleted: the teardown restores it
    monkeypatch.delenv("RMW_IMPLEMENTATION")
    with pytest.raises(SystemExit) as stop:
        R.main()
    assert str(stop.value) == (f"{missing} not found in {str(exts).replace(os.sep, '/')}; Isaac Sim was not started, "
                               "because enabling a missing extension could make Kit fetch it from NVIDIA's extension "
                               "registry")
    assert "RMW_IMPLEMENTATION" not in os.environ and not (tmp_path / "m0").exists()


def test_error_text():
    assert R.error_text("RuntimeError: no bridge", False, False) == "RuntimeError: no bridge"   # the exception wins
    assert R.error_text(None, False, False) == "enable_extension returned False"
    assert R.error_text(None, True, False) == "isaacsim.ros2.bridge is not enabled after 10 app updates"
    assert R.error_text(None, True, True) is None


def test_extension_path():
    enabled = {"a": "D:/exts/a", "b": ""}
    app_utils = types.SimpleNamespace(is_extension_enabled=lambda name: name in enabled,
                                      get_extension_path=lambda name: enabled[name])   # KeyError for "c"
    assert R.extension_path(app_utils, "a") == "D:/exts/a"
    assert R.extension_path(app_utils, "b") is None             # Kit gave no path
    assert R.extension_path(app_utils, "c") is None             # not enabled: no path is asked


@pytest.mark.parametrize("fallback", [True, False])
def test_library_check_runs_the_core_check_as_check_status_does(tmp_path, monkeypatch, fallback):
    core = str(tmp_path / R.CORE)
    asked = stand_in_carb(monkeypatch, fallback)
    monkeypatch.setenv("ROS_DISTRO", "jazzy")
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        return subprocess.CompletedProcess(args, 126, stdout=b"loading\n", stderr=b"LoadLibrary error: 126\n")

    monkeypatch.setattr(subprocess, "run", run)
    folder = os.path.abspath(os.path.join(core, "bin"))
    lib = os.path.join(os.path.abspath(os.path.join(core, "jazzy", "lib")), "") if fallback else ""
    assert R.library_check(core) == (f"the core extension's library check, run again ({R.CHECK_EXE} "
                                     f"{lib if fallback else chr(34) * 2}), gave exit status 126: loading\n"
                                     "LoadLibrary error: 126")
    assert asked == [R.LIB_FALLBACK]
    assert calls == [([os.path.join(folder, R.CHECK_EXE), lib],
                      {"cwd": folder, "capture_output": True, "timeout": 120})]
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: subprocess.CompletedProcess(args, 0, b"", b""))
    assert R.library_check(core).endswith("gave exit status 0 and no output")


@pytest.mark.parametrize("error", [FileNotFoundError(2, "The system cannot find the file specified"),
                                   subprocess.TimeoutExpired("check.exe", 120)])
def test_library_check_says_why_it_could_not_run(tmp_path, monkeypatch, error):
    stand_in_carb(monkeypatch, True)

    def run(args, **kwargs):
        raise error

    monkeypatch.setattr(subprocess, "run", run)
    assert R.library_check(str(tmp_path / R.CORE)) == ("the core extension's library check could not be run again "
                                                       f"({type(error).__name__}: {error})")


def test_run_writes_the_record_of_an_enabled_bridge(tmp_path, monkeypatch, capsys):
    out, checked = stand_ins_for_run(tmp_path, monkeypatch)
    (tmp_path / "core" / "jazzy" / "lib").mkdir(parents=True)
    log = stand_in_app_utils(monkeypatch, {R.BRIDGE: BRIDGE_PATH, R.CORE: str(tmp_path / "core")})
    app = StandInApp()
    assert R.run(app) is True
    record = {"bridge_enabled": True, "error": None, "bridge_path": BRIDGE_PATH, "core_path": str(tmp_path / "core"),
              "jazzy_lib": True, "ros_distro_loaded": "jazzy",
              "env": {"ROS_DISTRO": "jazzy", "RMW_IMPLEMENTATION": "rmw_zenoh_cpp", "ROS_DOMAIN_ID": None},
              "isaac": "6.2.0.0"}
    assert out.read_text(encoding="utf-8") == json.dumps(record, indent=1) + "\n"
    assert (log, app.updates, checked) == ([R.BRIDGE], R.UPDATES, [])
    lines = capsys.readouterr().out.splitlines()
    assert re.fullmatch(r"enable_extension\(isaacsim\.ros2\.bridge\) returned True after \d+\.\d+ s", lines[0])
    assert re.fullmatch(r"10 app updates in \d+\.\d+ s", lines[1])
    assert lines[2:] == [f"ROS2 CHECK {json.dumps(record)}", f"wrote {out}",
                         "RESULT: the ROS 2 bridge is enabled, ROS_DISTRO jazzy"]


def test_run_records_why_the_bridge_is_not_enabled(tmp_path, monkeypatch, capsys):
    out, checked = stand_ins_for_run(tmp_path, monkeypatch)
    stand_in_app_utils(monkeypatch, {}, raises=RuntimeError("no rmw"))     # Kit disabled both ROS 2 extensions
    assert R.run(StandInApp()) is True
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["error"] == "RuntimeError: no rmw; the check's text"
    assert (record["bridge_enabled"], record["bridge_path"], record["core_path"], record["jazzy_lib"]) == (
        False, None, None, True)                                # jazzy/lib found in EXTS, where the start checks look
    assert checked == [os.path.join(str(tmp_path / "exts"), R.CORE)]
    lines = capsys.readouterr().out.splitlines()
    assert re.fullmatch(r"enable_extension\(isaacsim\.ros2\.bridge\) raised RuntimeError: no rmw after \d+\.\d+ s",
                        lines[0])
    assert lines[-1] == "RESULT: the ROS 2 bridge is not enabled: RuntimeError: no rmw; the check's text"


def test_run_refuses_an_existing_record(tmp_path, monkeypatch):
    out, _ = stand_ins_for_run(tmp_path, monkeypatch)
    out.write_text("old", encoding="utf-8")
    stand_in_app_utils(monkeypatch, {}, returns=False)
    with pytest.raises(FileExistsError):
        R.run(StandInApp())
    assert out.read_text(encoding="utf-8") == "old"


def test_the_script_prints_and_times_through_isaac_app(tmp_path, monkeypatch):
    assert not hasattr(R, "say") and not hasattr(R, "seconds")          # no copies of isaac_app's helpers
    said, started, finished = [], [], []
    monkeypatch.setattr(A, "say", said.append)
    monkeypatch.setattr(A, "seconds", lambda began: 0.25)
    out, _ = stand_ins_for_run(tmp_path, monkeypatch)
    (tmp_path / "exts" / R.BRIDGE).mkdir()                              # both extension folders exist
    stand_in_app_utils(monkeypatch, {}, returns=False)
    app = StandInApp()
    monkeypatch.setattr(A, "start", lambda config=None: started.append(config) or app)
    monkeypatch.setattr(A, "finish", lambda app, updates=5, exit_code=0: finished.append(exit_code))
    R.main()
    assert started[0]["extra_args"] == A.kit_args() + [R.JAZZY_ARG] and finished == [0] and out.exists()
    assert said[0].startswith("environment before start(): ") and said[1] == "STARTED after 0.25 s"
    assert said[2:4] == ["enable_extension(isaacsim.ros2.bridge) returned False after 0.25 s",
                         "10 app updates in 0.25 s"]
