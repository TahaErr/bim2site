"""M4 Task 1: frozen.load, the only way M4 imports the frozen CMP 728 modules robot.py and tours.py, and the sha256
prefixes of the frozen files that M4's ports and oracles follow (conftest.M4_FROZEN_PREFIXES, FROZEN_PY_PREFIXES).

frozen.load puts scripts/cmp728 at the front of sys.path only for the import and puts sys.path back as it was, also
when the import raises; loading tours reads no data (map tours-datagen 1 and 10): no file under work/, not
scripts/p0_common.py, and nothing written under scripts/cmp728 (the child runs with -B, as every project Python does).
"""
import hashlib
import json
import os
import subprocess
import sys

import pytest

import frozen
import paths as P
from conftest import FROZEN_PY_PREFIXES, ISAAC_DIR, M4_FROZEN_PREFIXES

CMP = os.path.join(os.path.dirname(ISAAC_DIR), "cmp728")
FROZEN_FILES = {"vehicles_sha256": os.path.join(CMP, "sim3d", "web", "vehicles.js"),
                "lidar_sha256": os.path.join(CMP, "sim3d", "web", "lidar.js"),
                "sensors_sha256": os.path.join(CMP, "sim3d", "web", "sensors.js"),
                "three_sha256": os.path.join(CMP, "sim3d", "vendor", "node_modules", "three", "build",
                                             "three.module.js"),
                "robot_sha256": os.path.join(CMP, "robot.py"),
                "tours_sha256": os.path.join(CMP, "tours.py")}


def form(path: str) -> str:
    """path as the guards compare it: absolute, lower case, forward slashes."""
    return os.path.abspath(path).replace("\\", "/").lower()


def test_frozen_dir():
    assert form(frozen.FROZEN_DIR) == form(CMP) and frozen.NAMES == ("robot", "tours")


def test_frozen_load_restores_path():
    before = list(sys.path)
    for name in ("robot", "tours"):
        module = frozen.load(name)
        assert sys.path == before
        assert form(os.path.dirname(module.__file__)) == form(frozen.FROZEN_DIR)
    for bad in ("p0_common", "croprule", "robot.py", "", "../robot"):
        with pytest.raises(ValueError):
            frozen.load(bad)
    assert sys.path == before


def test_frozen_load_restores_path_when_import_fails(monkeypatch):
    before = list(sys.path)

    def boom(name):
        sys.path.insert(0, "somewhere")                 # as robot.py and tours.py insert their own folder
        raise ImportError("boom")

    monkeypatch.setattr(frozen.importlib, "import_module", boom)
    with pytest.raises(ImportError):
        frozen.load("robot")
    assert sys.path == before


def test_frozen_load_refuses_a_module_from_elsewhere(monkeypatch, tmp_path):
    fake = type(sys)("robot")
    fake.__file__ = str(tmp_path / "robot.py")
    monkeypatch.setattr(frozen.importlib, "import_module", lambda name: fake)
    with pytest.raises(ValueError):
        frozen.load("robot")


def test_frozen_load_reads_nothing():
    code = ("import json, os, sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "events = []\n"
            "def hook(event, args):\n"
            "    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):\n"
            "        events.append([os.path.abspath(os.fsdecode(args[0])),"
            " args[1] if isinstance(args[1], str) else None, args[2] if isinstance(args[2], int) else 0])\n"
            "sys.addaudithook(hook)\n"
            "import frozen\n"
            "frozen.load('tours')\n"
            "frozen.load('robot')\n"
            "print(json.dumps(events))\n")
    done = subprocess.run([sys.executable, "-B", "-c", code, ISAAC_DIR], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    events = json.loads(done.stdout.strip().splitlines()[-1])
    work = form(os.path.join(P.PROJECT, "work")) + "/"
    cmp_dir = form(CMP) + "/"
    p0 = form(os.path.join(P.PROJECT, "scripts", "p0_common.py"))
    writes = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
    for path, mode, flags in events:                    # every path made absolute (file descriptors left out)
        p = form(path)
        assert not p.startswith(work), path
        assert p != p0, path
        if p.startswith(cmp_dir):
            writing = (mode is not None and any(c in mode for c in "wax+")) or bool(flags & writes)
            assert not writing, path


def test_no_isaac_module_named_like_frozen():
    for name in ("robot.py", "tours.py", "croprule.py", "real_frames.py", "site_geom.py"):
        assert not os.path.exists(os.path.join(ISAAC_DIR, name)), name


def test_m4_prefixes():
    assert set(M4_FROZEN_PREFIXES) == {"vehicles_sha256", "lidar_sha256", "sensors_sha256", "three_sha256"}
    assert set(FROZEN_PY_PREFIXES) == {"robot_sha256", "tours_sha256"}
    for key, prefix in {**M4_FROZEN_PREFIXES, **FROZEN_PY_PREFIXES}.items():
        with open(FROZEN_FILES[key], "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest()[:16] == prefix, key
