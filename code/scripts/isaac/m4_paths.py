"""M4's places: where milestone M4 writes its trajectories, checks, probe outputs and tour runs (M4 Task 1).

Interface:
    M4 = 'm4'
    M4_KINDS = ('trajectories', 'probe', 'tour_runs', 'checks')
    m4_folder(kind: str, *parts: str) -> str
        paths.OUT_DIR/m4/<kind>/<parts...> for 'trajectories' and 'checks' (project outputs) and
        paths.ISX_OUT/m4/<kind>/<parts...> for 'probe' and 'tour_runs' (Isaac outputs), with the roots read at call
        time; ValueError for another kind or a part that is not a plain name (paths.PLAIN).

paths.MILESTONE stays 'm3', so every M1 to M3 helper keeps its folders. The folder of tour runs is named 'tour_runs',
since '/replay/' is one of the guards' refusal marks. This module reads and writes no file and makes no folder; it
imports only the standard library and paths.
"""
from __future__ import annotations

import os

import paths

M4 = "m4"
M4_KINDS = ("trajectories", "probe", "tour_runs", "checks")
_PROJECT_KINDS = ("trajectories", "checks")              # written under paths.OUT_DIR; the others under paths.ISX_OUT


def m4_folder(kind: str, *parts: str) -> str:
    """The folder of an M4 output: OUT_DIR/m4/<kind>/<parts...> for 'trajectories' and 'checks', ISX_OUT/m4/<kind>/
    <parts...> for 'probe' and 'tour_runs'. ValueError naming the kind when it is not one of M4_KINDS, and naming the
    part when a part is not a plain folder name (letters, digits, '_' and '-')."""
    if kind not in M4_KINDS:
        raise ValueError(f"M4 has no output kind {kind!r}; the kinds are {paths.joined(list(M4_KINDS))}")
    for part in parts:
        if not isinstance(part, str) or not paths.PLAIN.fullmatch(part):
            raise ValueError(f"{part!r} is not a plain folder name")
    root = paths.OUT_DIR if kind in _PROJECT_KINDS else paths.ISX_OUT
    return os.path.join(root, M4, kind, *parts)
