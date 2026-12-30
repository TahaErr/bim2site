"""The one way M4 imports the frozen CMP 728 modules robot.py and tours.py (M4 Task 1).

Interface:
    FROZEN_DIR: scripts/cmp728, where the frozen modules lie (never edited, never written).
    NAMES = ('robot', 'tours')
    load(name: str) -> types.ModuleType
        the frozen module name, imported by its plain name with FROZEN_DIR at the front of sys.path; sys.path is put
        back exactly as it was afterwards, also when the import raises (robot.py and tours.py insert their own folder
        at import). ValueError for another name, and for a module of that name that does not come from FROZEN_DIR.

Of the frozen modules M4 uses only tours.py's pure functions and robot.py's planner and tracker; the readers of
tours.py, croprule, real_frames and site_geom are never called. Importing robot reads robot.py itself (its own hash),
and importing tours reads no data file (map tours-datagen 1 and 10). Every project Python runs with -B, so no bytecode
is written into scripts/cmp728. This module reads and writes no file; it imports only the standard library.
"""
from __future__ import annotations

import importlib
import os
import sys
import types

FROZEN_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cmp728")
NAMES = ("robot", "tours")


def _form(path: str) -> str:
    """path as a comparable string: absolute, case-folded and with one kind of separator."""
    return os.path.normcase(os.path.abspath(path))


def load(name: str) -> types.ModuleType:
    """The frozen module robot or tours, imported from FROZEN_DIR with sys.path put back afterwards (also when the
    import raises). ValueError naming the module when it is not one of NAMES or does not lie in FROZEN_DIR."""
    if name not in NAMES:
        raise ValueError(f"frozen.load loads only {' and '.join(NAMES)}, not {name!r}")
    saved = list(sys.path)
    sys.path.insert(0, FROZEN_DIR)
    try:
        module = importlib.import_module(name)
    finally:
        sys.path[:] = saved
    file = getattr(module, "__file__", None)
    if not file or _form(os.path.dirname(file)) != _form(FROZEN_DIR):
        raise ValueError(f"the module {name} came from {file!r}, not from {FROZEN_DIR}")
    return module
