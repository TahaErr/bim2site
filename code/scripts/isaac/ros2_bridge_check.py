"""ROS 2 tools check (M0): does Isaac Sim's ROS 2 bridge start in the pip install, with its bundled Jazzy libraries?

    PYTHONIOENCODING=utf-8 D:/isaac/env/python.exe -B scripts/isaac/ros2_bridge_check.py

Before start() the script stops with "rename work/out/isaac/m0/ros2_check.json to ros2_check.<YYYYmmdd-HHMM>.json
first" when that file exists. It also stops before start() when the extension folder isaacsim.ros2.bridge or
isaacsim.ros2.core is missing from the exts folder of the Isaac Sim install (EXTS), because enabling a missing
extension could make Kit fetch it from NVIDIA's extension registry (ruling R6). It then sets RMW_IMPLEMENTATION to
rmw_zenoh_cpp unless it is set already, leaves ROS_DISTRO unset, and starts Isaac Sim with
isaac_app.launch_config(extra_args=isaac_app.kit_args() + [JAZZY_ARG]): a pip install otherwise loads the bundled
Humble libraries on Windows (the Jazzy and Zenoh default belongs to the standalone launcher). When ROS_DISTRO is unset,
the core extension loads the distribution of that setting and puts its name in ROS_DISTRO.

After start() it enables isaacsim.ros2.bridge with isaacsim.core.experimental.utils.app.enable_extension inside
try/except, makes ten app updates and writes the result to work/out/isaac/m0/ros2_check.json:
    bridge_enabled     is_extension_enabled("isaacsim.ros2.bridge")
    error              null when the bridge is enabled and enable_extension neither raised nor returned False.
                       Otherwise the type and text of the exception when enable_extension raised, else
                       "enable_extension returned False" when it returned False, else "isaacsim.ros2.bridge is not
                       enabled after 10 app updates"; when the bridge is not enabled, the output of the core
                       extension's library check follows (library_check)
    bridge_path        get_extension_path("isaacsim.ros2.bridge"), as Kit gives it; null when it is not enabled (Kit
                       finds the path through the id of the enabled extension)
    core_path          get_extension_path("isaacsim.ros2.core") in the same way
    jazzy_lib          whether a folder jazzy/lib exists under the core extension's folder: core_path, or the
                       folder isaacsim.ros2.core in EXTS when core_path is null
    ros_distro_loaded  os.environ.get("ROS_DISTRO") after the updates
    env                ROS_DISTRO, RMW_IMPLEMENTATION and ROS_DOMAIN_ID from os.environ after the updates (null when
                       unset)
    isaac              the version of the installed isaacsim package, "6.2.0.0"
A failure to enable the bridge is a result: it is recorded, and either result feeds M8. The core extension does not
raise when its libraries do not load. Its check_status (impl/extension.py) runs its check program CHECK_EXE in a
separate process, logs "ROS2 Bridge startup failed" when the program fails and disables the core extension, and Kit
then disables the bridge. The program's message goes to the console only. So when the bridge is not enabled,
library_check runs CHECK_EXE again as check_status runs it, in the same environment, and the error records its exit
status and output. finish() then makes five updates and closes Isaac Sim with exit status 0 once the record is
written; a Python exception prints its traceback, leaves the record unwritten and gives exit status 1.

No ROS install and no download. Usage telemetry is off (the headless default and the kit_args flag); Kit's crash
reporter is on by default, and Kit may contact NVIDIA's extension registry at start-up. The script opens no file: its
folder checks only stat paths, and the record is created new by paths.write_new (never overwritten).
"""
from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
import sys
import time
import traceback

import isaac_app
import paths

OUT = os.path.join(paths.OUT_DIR, "m0", "ros2_check.json")
RENAME = "rename {file} to ros2_check.<YYYYmmdd-HHMM>.json first"
EXTS = os.path.join(sys.prefix, "Lib", "site-packages", "isaacsim", "exts")     # the pip install's extensions
BRIDGE, CORE = "isaacsim.ros2.bridge", "isaacsim.ros2.core"
JAZZY_ARG = "--/exts/isaacsim.ros2.bridge/ros_distro=jazzy"
ENV_NAMES = ("ROS_DISTRO", "RMW_IMPLEMENTATION", "ROS_DOMAIN_ID")
UPDATES = 10
CHECK_EXE = "isaacsim.ros2.core.check.exe"            # the core extension's library check, in its bin folder
LIB_FALLBACK = "/exts/isaacsim.ros2.bridge/internal_lib_fallback"    # true when the core uses its bundled libraries


def environment() -> dict:
    """{name: os.environ.get(name)} for ENV_NAMES."""
    return {name: os.environ.get(name) for name in ENV_NAMES}


def error_text(raised: str | None, returned, enabled: bool) -> str | None:
    """The error of the enable step: raised (the exception's type and text) when enable_extension raised; else a
    sentence when it returned False, or when the bridge is not enabled after the updates; else None."""
    if raised is not None:
        return raised
    if not returned:
        return "enable_extension returned False"
    if not enabled:
        return f"{BRIDGE} is not enabled after {UPDATES} app updates"
    return None


def extension_path(app_utils, name: str) -> str | None:
    """Kit's path of the extension name when it is enabled, else None."""
    if not app_utils.is_extension_enabled(name):
        return None
    return app_utils.get_extension_path(name) or None


def library_check(core_dir: str) -> str:
    """The core extension's library check run again as its check_status runs it: CHECK_EXE from core_dir/bin, in that
    folder, with the argument core_dir/<ROS_DISTRO>/lib/ when the carb setting LIB_FALLBACK is true (the core uses its
    bundled libraries) and "" otherwise, in this process's environment. A sentence with the program's exit status and
    output (stdout, then stderr), or with the reason it could not run."""
    import carb.settings
    if carb.settings.get_settings().get_as_bool(LIB_FALLBACK):
        lib = os.path.join(os.path.abspath(os.path.join(core_dir, os.environ.get("ROS_DISTRO", ""), "lib")), "")
    else:
        lib = ""
    folder = os.path.abspath(os.path.join(core_dir, "bin"))
    try:
        done = subprocess.run([os.path.join(folder, CHECK_EXE), lib], cwd=folder, capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as error:
        return f"the core extension's library check could not be run again ({type(error).__name__}: {error})"
    output = (done.stdout + done.stderr).decode("utf-8", "replace").strip()
    argument = lib if lib else '""'
    return (f"the core extension's library check, run again ({CHECK_EXE} {argument}), gave exit status "
            f"{done.returncode}" + (f": {output}" if output else " and no output"))


def run(app) -> bool:
    """Everything after start(): enable the bridge, make UPDATES app updates, write OUT. True once OUT is written."""
    import isaacsim.core.experimental.utils.app as app_utils

    raised, returned = None, None
    began = time.perf_counter()
    try:
        returned = app_utils.enable_extension(BRIDGE)
    except Exception as error:               # a failure to enable is a result, recorded in error
        raised = f"{type(error).__name__}: {error}"
    isaac_app.say(f"enable_extension({BRIDGE}) {'raised ' + raised if raised else 'returned ' + repr(returned)} "
                  f"after {isaac_app.seconds(began)} s")
    began = time.perf_counter()
    for _ in range(UPDATES):
        app.update()
    isaac_app.say(f"{UPDATES} app updates in {isaac_app.seconds(began)} s")
    enabled = bool(app_utils.is_extension_enabled(BRIDGE))
    core_path = extension_path(app_utils, CORE)
    core_dir = core_path or os.path.join(EXTS, CORE)    # Kit's path, else the folder that the start checks found
    error = error_text(raised, returned, enabled)
    if not enabled:
        error += "; " + library_check(core_dir)
    record = {"bridge_enabled": enabled,
              "error": error,
              "bridge_path": extension_path(app_utils, BRIDGE),
              "core_path": core_path,
              "jazzy_lib": os.path.isdir(os.path.join(core_dir, "jazzy", "lib")),
              "ros_distro_loaded": os.environ.get("ROS_DISTRO"),
              "env": environment(),
              "isaac": importlib.metadata.version("isaacsim")}
    isaac_app.say(f"ROS2 CHECK {json.dumps(record)}")
    paths.write_new(OUT, (json.dumps(record, indent=1) + "\n").encode("utf-8"))
    isaac_app.say(f"wrote {paths.shown(OUT)}")
    if enabled:
        isaac_app.say(f"RESULT: the ROS 2 bridge is enabled, ROS_DISTRO {record['ros_distro_loaded']}")
    else:
        isaac_app.say(f"RESULT: the ROS 2 bridge is not enabled: {record['error']}")
    return True


def main() -> None:
    """Stop before start() when OUT exists or an extension folder is missing; else set RMW_IMPLEMENTATION when unset,
    start Isaac Sim with JAZZY_ARG, run() and finish() with exit status 0 once OUT is written and 1 otherwise."""
    if os.path.lexists(OUT):
        raise SystemExit(RENAME.format(file=paths.shown(OUT)))
    missing = [name for name in (BRIDGE, CORE) if not os.path.isdir(os.path.join(EXTS, name))]
    if missing:
        raise SystemExit(f"{' and '.join(missing)} not found in {EXTS.replace(os.sep, '/')}; Isaac Sim was not "
                         "started, because enabling a missing extension could make Kit fetch it from NVIDIA's "
                         "extension registry")
    os.environ.setdefault("RMW_IMPLEMENTATION", "rmw_zenoh_cpp")
    isaac_app.say(f"environment before start(): {json.dumps(environment())}")
    began = time.perf_counter()
    app = isaac_app.start(isaac_app.launch_config(extra_args=isaac_app.kit_args() + [JAZZY_ARG]))
    isaac_app.say(f"STARTED after {isaac_app.seconds(began)} s")
    written = False
    try:
        written = run(app)
    except Exception:
        traceback.print_exc()
    finally:
        isaac_app.finish(app, exit_code=0 if written else 1)


if __name__ == "__main__":
    main()
