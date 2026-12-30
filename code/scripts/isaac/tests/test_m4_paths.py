"""M4 Task 1: M4's places (m4_paths) and the M3 records that M4 must leave fresh.

M4 writes its trajectories and checks under paths.OUT_DIR/m4 and its probe outputs and tour runs under
paths.ISX_OUT/m4, through m4_paths.m4_folder, while paths.MILESTONE stays 'm3'. No module that an M1 to M3 record hashes
may change (Global Constraints): test_m3_hashed_modules_unchanged pins the sha256 of every module in the union of the
CODE_FILES of draw_usd, scene_usd, site_usd, pbr_bake, encode and render_frames, as the lead read them from
.superpowers/sdd/2026-12-10-isaac-m4-vehicles-sensors/snap/m4-base before Task 1 (11 Dec 2026).
"""
import ast
import hashlib
import os

import pytest

import m4_paths as M
import paths as P
from conftest import ISAAC_DIR, needs_stage

# the sha256 of each module that an M1 to M3 record hashes, read from snap/m4-base before Task 1
M3_HASHED = {
    "camera.py": "e069d974cbc0d22335a1091a705f65bdeb916cbfb884472545fd78e120f8ee68",
    "clutter.py": "44eecce47d79b27b3db81e1d41d8b66a54ae56c7ee0f89dc308f4ddbf5a49d09",
    "draw_usd.py": "e0de7be7f0321acdde1d34c2f079b29d2bf4d3929e29cc6980e05070459995d0",
    "encode.py": "26d0b2bb43773104ddb8e0d005a1f73c30016da2d5f266afaa10912018f4f9a0",
    "figures.py": "41a4a56e368c5dc46b98ed223e309a569971e1d9729ce8b51aba45d9e1f1c4fa",
    "frame_ref.py": "93bf3a300e45732845d81fe8b7160977ab6bf1a62a2dcc12de9f8e9fe1df791e",
    "inset.py": "b162b5484fcdc8a626de5611c3bd3dbc2cdab4a1e1f77df443ca6939a15b677f",
    "isaac_app.py": "5698c40142fdc9ed1e28d4abc752aaf96d345cb629acb5852b6605994896791c",
    "jsnum.py": "a7c5ef586d1bc5b9cc4fca15f90c5baea58f1ef4fe1817cea57c9bba5595d6d9",
    "labels.py": "d81241d9d2928b18a73b8b384ac5daeae52c584aab77b132a417822d9804d486",
    "look.py": "19292dd46b0a3d3ed994fbf1754e0d600714a00a453ad6725b0ee59deac302ca",
    "meshes.py": "072e76aef4e4f3d60cfc5bb8aaba897fd4fced4744a3800b947707b657ea5976",
    "parts.py": "56a55c918c6fb9e663ecbacb71c810956228e4e4783cda7e51c5d0aac555d6dc",
    "paths.py": "6d5e545adefd7ba5d518945aa7f5eade284c5c0cb0ebbe828c134e636e758b47",
    "pbr.py": "9256901b61df4c14de90ef6c34ecdf4273f8006d5deea1081175cb5353c52fa0",
    "pbr_bake.py": "4391a96decc3ba9f4076f43dcc73c9fee6ea35fcfdaa68a309362dc43d7b655a",
    "render_frames.py": "4d28505360202c7c73c267cd3db4e20b4a9729d48eeffbbfd49d6d3c7ee6588e",
    "scene_pkg.py": "5305898284bc7234b9e081ee866cd204bf245c926c9873e96f09125c08060ece",
    "scene_usd.py": "520c649e228f53ef4f3280403614c23d37ba5690ad58dfad49800401cc093b20",
    "shapes.py": "3f60e224fa51d7ce357169fa422db06198dbce86aece0bd2f9992e71a68dec35",
    "site_extra.py": "02027487ee4f9dac2ab21a08c5d4d06bf50828fd99d50038ff641a187a03eb25",
    "site_models.py": "84b878aad74f0750349a7410400c779bb68dd1d0d9b3b4f19eb30ea8b2734ffe",
    "site_usd.py": "fbb68206eff48ab1609775d5f2b2c879a23c3afd01f985fd9da85894b027169b",
    "states.py": "416d198cbb99f5aa444f0dd1b4758ea8287e2effa9b8ae167186daa28bdac743",
}
HASHING_SCRIPTS = ("draw_usd", "scene_usd", "site_usd", "pbr_bake", "encode", "render_frames")


def code_files(module: str) -> tuple:
    """The CODE_FILES tuple of scripts/isaac/<module>.py, read from its source (the module is not imported)."""
    with open(os.path.join(ISAAC_DIR, module + ".py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CODE_FILES" for t in node.targets):
            return tuple(ast.literal_eval(node.value))
    raise AssertionError(f"{module}.py has no CODE_FILES")


def test_m4_places(monkeypatch, tmp_path):
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out")); monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    assert M.m4_folder("trajectories", "t0") == os.path.join(str(tmp_path / "out"), "m4", "trajectories", "t0")
    assert M.m4_folder("checks") == os.path.join(str(tmp_path / "out"), "m4", "checks")
    assert M.m4_folder("probe", "a", "b") == os.path.join(str(tmp_path / "isx"), "m4", "probe", "a", "b")
    assert M.m4_folder("tour_runs", "full", "t1") == os.path.join(str(tmp_path / "isx"), "m4", "tour_runs", "full",
                                                                 "t1")
    for kind, part in (("stages", "x"), ("checks", "a/b"), ("probe", ".."), ("replay", "x"), ("trajectories", ""),
                       ("checks", "a b"), ("probe", None)):
        with pytest.raises(ValueError):
            M.m4_folder(kind, part)


def test_m4_folders_writable():                       # no M4 folder carries a refusal mark such as '/replay/'
    for kind in M.M4_KINDS:
        path = os.path.join(M.m4_folder(kind, "x"), "f.json")
        assert P.check_writable(path) and P.check_allowed(path)


def test_milestone_stays_m3():
    assert P.MILESTONE == "m3" and M.M4 == "m4"
    assert M.M4_KINDS == ("trajectories", "probe", "tour_runs", "checks")


def test_needs_stage(tmp_path):
    present = tmp_path / "stage.usda"
    present.write_bytes(b"#usda 1.0\n")
    assert needs_stage(str(present)).args == (False,)
    assert needs_stage(str(tmp_path / "missing.usda")).args == (True,)


def test_m3_hashed_modules_unchanged():
    union = set()
    for module in HASHING_SCRIPTS:
        union |= set(code_files(module))
    assert union == set(M3_HASHED)
    for name, digest in sorted(M3_HASHED.items()):
        with open(os.path.join(ISAAC_DIR, name), "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == digest, f"{name} changed since M3"
