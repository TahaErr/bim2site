"""M5 Task 1: M5's places and records (m5_paths).

M5 writes its records under paths.OUT_DIR/m5 (work/out/isaac/m5) and its assets, stages, layers, captures and encoded
frames under paths.ISX_OUT/m5 (D:/isaac/out/m5), through m5_paths.m5_folder, while paths.MILESTONE stays 'm3'. Every
name that M5 gives a folder, a render set or a label pass passes m5_paths.check_name, which refuses a name that is not
plain, a mark of paths._REFUSED, a mark of the read guard of the samedata comparison (scripts/samedata/compare.py) and
the folder name 'labels'. Since design 5.12 (13 Dec 2026, M5 Task 25) the render sets are varied, single and even, each
in the variants site and nosite: a no-site set or label pass is named after its with-site twin with '_nosite'
(variant_name), and the plain set stays readable as a record outside every default. m5_paths copies the comparison's
marks and imports nothing from scripts/samedata; this file reads compare.py as source, since importing it would load a
second module named compare beside scripts/isaac's.
m5_paths also holds the folder of a draw's M5 build and the checks of its build record with which m5_stages.load_built
begins (read_build, Review Focus 1), since they need no pxr and render_list.main makes them before start().
"""
import ast
import copy
import json
import os
import re
import sys

import pytest

import m5_paths as M
import paths as P
from conftest import ISAAC_DIR, import_closure

SAMEDATA_COMPARE = os.path.join(os.path.dirname(ISAAC_DIR), "samedata", "compare.py")
MARKED = ["replay", "kontrol", "realistic", "q7", "labels", "../x", "a b"]
UNKNOWN_KINDS = ["trajectories", "probe", "tour_runs", "checks", "labels", "Records", "raw/x", "", None]


def form(path: str) -> str:
    """path as the guards compare it: absolute, lower case, forward slashes."""
    return os.path.abspath(path).replace("\\", "/").lower()


def test_m5_folder_places(monkeypatch, tmp_path):
    records = os.path.join(P.PROJECT, "work", "out", "isaac", "m5", "records")
    assert M.m5_folder("records") == records
    assert M.m5_folder("records", "hlg_check") == os.path.join(records, "hlg_check")
    for kind in ("assets", "stages", "layers", "raw", "encoded"):
        path = M.m5_folder(kind, "aksam1212", "varied", "c000_f0000")
        assert path == os.path.join("D:/isaac/out", "m5", kind, "aksam1212", "varied", "c000_f0000")
        assert form(path) == f"d:/isaac/out/m5/{kind}/aksam1212/varied/c000_f0000"
    for kind in M.M5_KINDS:                    # a file in each place passes both guards and the comparison's marks
        path = os.path.join(M.m5_folder(kind, "x"), "f.json")
        assert P.check_writable(path) and P.check_allowed(path)
        assert not [mark for mark in M.SAMEDATA_MARKS if mark in form(path)]
        assert not set(form(path).split("/")) & set(M.SAMEDATA_FOLDERS)
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out")); monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    assert M.m5_folder("records", "a") == os.path.join(str(tmp_path / "out"), "m5", "records", "a")
    assert M.m5_folder("raw", "p", "flat", "k") == os.path.join(str(tmp_path / "isx"), "m5", "raw", "p", "flat", "k")
    assert os.listdir(tmp_path) == []          # the roots are read at call time, and no folder is made
    assert M.M5 == "m5" and M.M5_KINDS == ("assets", "stages", "layers", "raw", "encoded", "records")
    assert P.MILESTONE == "m3"


@pytest.mark.parametrize("kind", UNKNOWN_KINDS)
def test_unknown_kind_is_refused(kind):
    for parts in ((), ("x",)):
        with pytest.raises(ValueError, match=re.escape(f"M5 has no output kind {kind!r}")):
            M.m5_folder(kind, *parts)


@pytest.mark.parametrize("name", MARKED)
def test_marked_names_are_refused(name):
    with pytest.raises(ValueError, match=re.escape(repr(name))):
        M.check_name(name)
    for kind in M.M5_KINDS:                    # in every place and at every depth of a folder
        for parts in ((name,), ("aksam1212", name), ("aksam1212", "varied", name)):
            with pytest.raises(ValueError, match=re.escape(repr(name))):
                M.m5_folder(kind, *parts)


def test_marks_in_any_case_and_across_parts():
    for name in ("REAL", "Labels", "KONTROL", "Replay", "x_q7", "SfM", "ros2_bridge", "visit2", "main_finding",
                 "closed_scores", "closed_labels", "closed_keys", "w6_columns", "p2_student", "c105edc105edc105",
                 "closed-page-1", "closed_page_2", "", ".", "..", "a/b", "a\\b", "a.b", None, 7):
        with pytest.raises(ValueError):
            M.check_name(name)
    with pytest.raises(ValueError, match="docs/reports"):     # each part is plain and unmarked; the two together not
        M.m5_folder("records", "x_docs", "reports")
    assert M.m5_folder("records", "docs", "x") and M.m5_folder("records", "x", "reports")
    for name in ("aksam1212", "c000_f0000", "hlg_check", "skies", "gercekci-v2", "labels2"):
        assert M.check_name(name) == name


def test_sets_and_passes():
    # design 5.12 (the user's decisions of 13 Dec 2026, M5 Task 25): the single set took the plain set's place, and
    # every set and label pass has a no-site twin named after it with "_nosite"
    assert M.SETS == ("varied", "single", "even")
    assert M.VARIANTS == ("site", "nosite") and M.NOSITE_SUFFIX == "_nosite"
    assert M.LABEL_PASSES == ("flat", "tie")
    assert M.NOSITE_SETS == ("varied_nosite", "single_nosite", "even_nosite")
    assert M.NOSITE_LABEL_PASSES == ("flat_nosite", "tie_nosite")
    assert M.COLOUR_SETS == ("varied", "single", "even", "varied_nosite", "single_nosite", "even_nosite")
    for name in (M.M5, *M.M5_KINDS, *M.SETS, *M.VARIANTS, *M.LABEL_PASSES, *M.NOSITE_SETS, *M.NOSITE_LABEL_PASSES):
        assert M.check_name(name) == name      # each fixed name may name a folder
    # the plain set stays readable as a record (its name and folders are M5's) and leaves every default
    assert M.check_name("plain") == "plain" and M.m5_folder("encoded", "aksam1212", "plain", "c000_f0000")
    assert "plain" not in M.SETS + M.COLOUR_SETS + M.LABEL_PASSES + M.NOSITE_LABEL_PASSES


def test_variant_name():
    # a no-site set or label pass is its with-site twin's name and "_nosite"; the site variant keeps the name
    for name in M.SETS + M.LABEL_PASSES:
        assert M.variant_name(name, "site") == name
        assert M.variant_name(name, "nosite") == name + "_nosite"
    assert tuple(M.variant_name(name, "nosite") for name in M.SETS) == M.NOSITE_SETS
    assert tuple(M.variant_name(name, "nosite") for name in M.LABEL_PASSES) == M.NOSITE_LABEL_PASSES
    assert tuple(M.variant_name(name, v) for v in M.VARIANTS for name in M.SETS) == M.COLOUR_SETS
    for variant in ("both", "", "Site", "no_site", None):
        with pytest.raises(ValueError, match=re.escape(f"M5 has no variant {variant!r}")):
            M.variant_name("varied", variant)
    with pytest.raises(ValueError, match="'varied_nosite' is a no-site name already"):
        M.variant_name("varied_nosite", "nosite")
    with pytest.raises(ValueError, match="'flat_nosite' is a no-site name already"):
        M.variant_name("flat_nosite", "site")
    for name in ("a b", "real", "labels", "", None):
        with pytest.raises(ValueError):
            M.variant_name(name, "site")


def test_samedata_marks_copy_the_comparison():
    with open(SAMEDATA_COMPARE, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ("REFUSED_MARKS", "REFUSED_FOLDERS"):
                    found[target.id] = ast.literal_eval(node.value)
    assert found == {"REFUSED_MARKS": M.SAMEDATA_MARKS, "REFUSED_FOLDERS": M.SAMEDATA_FOLDERS}


def test_record_bytes():
    record = {"plan": "aksam1212", "sha256": "0" * 64, "note": "a\r\nb", "values": [0.5, 1, None, True],
              "draw": {"sun_elevation": 41.5}}
    data = M.record_bytes(record)
    assert data == P.json_bytes(record) and json.loads(data.decode("utf-8")) == record
    assert b"\r" not in data and data.endswith(b"}\n") and not data.endswith(b"\n\n")
    with pytest.raises(ValueError):            # NaN and the infinities are not JSON
        M.record_bytes({"x": float("nan")})
    with pytest.raises(TypeError):
        M.record_bytes(["aksam1212"])


def test_read_build_checks_the_plan_draw(monkeypatch, tmp_path):
    # the checks with which m5_stages.load_built begins, pxr-free so that render_list.main makes them before start()
    # (Review Focus 1): the draw's stages folder and its build.json must exist, build.json must be a JSON object of the
    # dataset's draw, and the plan draw's scene_draw and storey records must be those that it records; ValueError
    # naming the draw otherwise, TypeError for a draw given by its key alone, and nothing is written
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx")); monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    draw = {"key": "c040_d02", "scene_draw": {"sun_elevation": 40.0, "sun_azimuth": 120.0},
            "storeys": [{"state": "concrete", "slab_above": True, "floor": True},
                        {"state": "erection", "slab_above": False, "floor": True}]}
    folder = os.path.join(str(tmp_path / "isx"), "m5", "stages", "ds", "c040_d02")
    assert M.stages_root() == os.path.join(str(tmp_path / "isx"), "m5", "stages") and M.BUILD_NAME == "build.json"
    assert M.draw_folder("ds", "c040_d02") == folder
    assert M.draw_folder("ds", "c040_d02", str(tmp_path / "x")) == os.path.join(str(tmp_path / "x"), "ds", "c040_d02")
    for root in (tmp_path / "isx" / "m3", tmp_path / "isx", tmp_path / "out" / "m5x"):
        with pytest.raises(ValueError, match="M5 writes its stages only under"):
            M.draw_folder("ds", "c040_d02", str(root))
    with pytest.raises(ValueError, match="'c 1' is not a plain name"):
        M.draw_folder("ds", "c 1")
    with pytest.raises(ValueError, match="draw c040_d02: no M5 build in "):
        M.read_build("ds", draw)
    os.makedirs(folder)
    with pytest.raises(ValueError, match="draw c040_d02: .* holds no build.json, an unfinished build; rename "):
        M.read_build("ds", draw)
    with pytest.raises(TypeError, match="plan draw"):
        M.read_build("ds", "c040_d02")
    with pytest.raises(ValueError, match="plan draw 'c040_d02': it needs"):
        M.read_build("ds", {"key": "c040_d02", "scene_draw": {}})
    path = os.path.join(folder, "build.json")
    sun, storeys = copy.deepcopy(draw), copy.deepcopy(draw)
    sun["scene_draw"].update(sun_azimuth=121.0, mixed=[])
    storeys["storeys"][1]["state"] = "concrete"
    storeys["storeys"].append({"state": "empty", "slab_above": False, "floor": False})
    again = "; build it again for this plan draw: rename "
    for n, (content, text) in enumerate((
            ([draw], "draw c040_d02: its build.json .* is not a JSON object"),
            ({"dataset": "other", "draw": "c040_d02", "plan_draw": draw}, "is the build of 'other''s draw 'c040_d02'"),
            ({"dataset": "ds", "draw": "c040_d02", "plan_draw": dict(draw, key="c040_d03")},
             "draw c040_d02: build.json records the draw 'c040_d03'" + again),
            ({"dataset": "ds", "draw": "c040_d02", "plan_draw": sun},
             "draw c040_d02: the plan draw's scene_draw differs from the one the stages were built for in mixed and "
             "sun_azimuth" + again),
            ({"dataset": "ds", "draw": "c040_d02", "plan_draw": storeys},
             "draw c040_d02: the plan draw's storey records differ from those the stages were built for in storey 1 "
             "and 2" + again))):
        if os.path.lexists(path):
            os.replace(path, f"{path}.{n}")
        with open(path, "xb") as f:
            f.write(M.record_bytes(content) if isinstance(content, dict) else json.dumps(content).encode("utf-8"))
        with pytest.raises(ValueError, match=text):
            M.read_build("ds", draw)
    os.replace(path, f"{path}.5")
    data = M.record_bytes({"dataset": "ds", "draw": "c040_d02", "plan_draw": draw, "settings": {}})
    with open(path, "xb") as f:
        f.write(data)
    found = M.read_build("ds", copy.deepcopy(draw))
    assert found == {"key": "c040_d02", "folder": folder, "rename": P.rename_text(folder),
                     "build": {"path": P.posix(path), "sha256": P.sha256(data), "content": json.loads(data)}}
    assert M.plan_mismatch("c040_d02", draw, draw) is None
    assert M.plan_mismatch("c040_d02", None, draw) == "build.json records the draw None"
    assert sorted(os.listdir(folder)) == ["build.json"] + [f"build.json.{n}" for n in range(1, 6)]
    assert sorted(os.listdir(tmp_path)) == ["isx"]


def test_code_files_are_the_import_closure():
    assert len(M.CODE_FILES) == len(set(M.CODE_FILES))
    assert set(M.CODE_FILES) == import_closure("m5_paths.py") == {"m5_paths.py", "paths.py"}
    with open(os.path.join(ISAAC_DIR, "m5_paths.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module.split(".")[0] if node.module and not node.level else "<relative>")
    # the standard library and paths only: nothing from scripts/samedata or another project folder
    assert {name for name in imported if name not in sys.stdlib_module_names} == {"paths"}


# ---- without_draws: the user's decision of 17 Dec 2026 (a draw left out of all ten arms)

def _two_draw_plan():
    return {"name": "p", "draws": [{"key": "c001_d00"}, {"key": "c001_d01"}],
            "frames": [{"key": "a", "draw": 0}, {"key": "b", "draw": 1}, {"key": "c", "draw": 0},
                       {"key": "d", "draw": 1}]}


def test_without_draws_leaves_out_the_frames_of_the_named_draws():
    plan = _two_draw_plan()
    before = copy.deepcopy(plan)
    kept, skipped = M.without_draws(plan, ["c001_d01"])
    assert [f["key"] for f in kept["frames"]] == ["a", "c"] and skipped == ["b", "d"]
    assert kept["draws"] == plan["draws"]                    # draw indices stay valid
    assert plan == before                                    # the plan itself is not changed


def test_without_draws_of_none_keeps_every_frame():
    kept, skipped = M.without_draws(_two_draw_plan(), [])
    assert [f["key"] for f in kept["frames"]] == ["a", "b", "c", "d"] and skipped == []


@pytest.mark.parametrize("draws, text", [(["c009_d00"], "c009_d00"), (["c001_d00", "c001_d01"], "no frame")])
def test_without_draws_refuses_an_unknown_draw_and_an_empty_result(draws, text):
    with pytest.raises(ValueError, match=text):
        M.without_draws(_two_draw_plan(), draws)
