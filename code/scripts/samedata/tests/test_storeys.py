"""M5 plan Task 18: the storey table of a shared plan (scripts/samedata/storeys.py, format samedata-storeys/1).

The tables here are made from the plan aksam1212 (work/out/samedata/plans, read only) and checked against the 2.5-D
copy's own triangles and renders (scene25d.build, render25d.render_frame) and against the browser's instance records
of the plan's dataset frames (their meta.json, read through paths once frame_ref confirms the base dataset; no image
of the dataset is read). The rendered frames were fixed before any render, and none has its camera on storey 2.
Files are written only into pytest's tmp_path, to which the tests point plan.PLANS_DIR.
"""
from __future__ import annotations

import collections
import copy
import functools
import hashlib
import json
import os
import sys

import numpy as np
import pytest

_SAMEDATA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_SAMEDATA, os.path.join(_SAMEDATA, "sim25d")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import plan as PL  # noqa: E402  (it puts scripts/isaac on sys.path)
import storeys as ST  # noqa: E402
import render25d as R25  # noqa: E402
import scene25d as S25  # noqa: E402
import clutter  # noqa: E402
import frame_ref  # noqa: E402
import parts  # noqa: E402
import paths  # noqa: E402
import states  # noqa: E402

PLAN = "aksam1212"
PLANS_DIR = PL.PLANS_DIR                       # the real plans folder, kept before any test points PL elsewhere
RICH = "c029_d03"                              # storey 3 stripping (panels), storey 4 formwork_deck (deck and props)
RENDER_KEYS = ("c029_f0016", "c000_f0021", "robot_browser-0000")    # fixed before any render: storey 4, drone, 3


@functools.lru_cache(maxsize=1)
def _plan() -> dict:
    return PL.read_plan(os.path.join(PLANS_DIR, PLAN + ".json"))


def aksam() -> dict:
    """A deep copy of the plan aksam1212 as plan.read_plan gives it (read once, from the real plans folder)."""
    return copy.deepcopy(_plan())


@functools.lru_cache(maxsize=1)
def _table() -> dict:
    return ST.storey_table(_plan())


def table() -> dict:
    """A deep copy of aksam1212's storey table (made once per session)."""
    return copy.deepcopy(_table())


def test_every_instance_of_a_draw_has_a_storey():
    p, t = aksam(), table()
    assert list(t["draws"]) == [d["key"] for d in p["draws"]]
    pkg = S25.load_package()
    for d in p["draws"]:
        values = set(np.unique(S25.build(pkg, d).inst).tolist()) - {0}    # 0: the ground (and the sky)
        got = t["draws"][d["key"]]
        assert list(got) == [str(v) for v in sorted(values)], d["key"]  # the draw's values, in ascending order
        assert all(isinstance(s, int) and not isinstance(s, bool) for s in got.values()), d["key"]
    frames = {f["key"]: f for f in p["frames"]}
    for key in RENDER_KEYS:
        frame = frames[key]
        assert frame["camera_storey"] != 2
        seen = set(np.unique(R25.render_frame(p, frame)["inst"]).tolist()) - {0}
        assert len(seen) >= 10, key
        assert {str(v) for v in seen} <= set(t["draws"][p["draws"][frame["draw"]]["key"]]), key


def test_parts_take_their_hosts_storey():
    p, t = aksam(), table()
    draw = next(d for d in p["draws"] if d["key"] == RICH)
    pkg = S25.load_package()
    eff = S25.effective(pkg, draw)
    drawn = parts.draw_parts(pkg, eff)
    got = t["draws"][RICH]
    assert drawn.vertical and drawn.deck
    for host in [*drawn.vertical, *drawn.deck]:
        assert got[str(host + 1)] == pkg.elements[host].storey, host
    assert {pkg.elements[h].storey for h in drawn.vertical} == {3, 4}
    # the plywood of the formwork_deck storey 4 forms the slabs and beams of storey 5, whose bodies are not drawn
    assert {pkg.elements[h].storey for h in drawn.deck} == {5}
    assert not any(states.body_drawn(pkg.elements[h], eff) for h in drawn.deck)
    tris = S25.build(pkg, draw)
    for kind in (S25.KIND_PART, S25.KIND_DECK):
        rows = tris.kind == kind
        assert rows.any(), kind
        for value in np.unique(tris.inst[rows]).tolist():
            assert got[str(value)] == pkg.elements[value - 1].storey, value


def test_props_and_site_items_take_their_own_storey():
    p, t = aksam(), table()
    pkg = S25.load_package()
    count = collections.Counter()
    for d in p["draws"]:
        eff = S25.effective(pkg, d)
        page = clutter.page_layout(pkg, eff, d["scene_draw"])
        got = t["draws"][d["key"]]
        for k, prop in page.props:                      # a page prop stands on its formwork_deck storey
            assert got[str(prop.id + 1)] == k and eff.state[k] in states.SHORING_STATES
            count["prop"] += 1
        for it in page.layout.items:
            for ident in S25.clutter_part_ids(it, page.field_prop_ids):
                assert got[str(ident + 1)] == it["storey"], (d["key"], it["id"])
            count[it["kind"]] += 1
    assert count["prop"] > 0 and len(count) > 5


def test_storeys_agree_with_the_browsers_instance_records():
    p, t = aksam(), table()
    folder = os.path.join(paths.DATASETS_DIR, p["dataset"])
    frame_ref.confirm_base_dataset(folder)              # opens the frame folders of the base dataset to paths
    checked = collections.Counter()
    for f in p["frames"]:
        if f["source"] != "dataset":
            continue
        combo, frame = f["key"].split("_")
        meta = paths.read_json(os.path.join(folder, "frames", combo, frame, "meta.json"))
        assert meta["scene"] == paths.SCENE_ID and "replay" not in meta
        assert meta["camera"]["storey"] == t["frames"][f["key"]] == f["camera_storey"]
        got = t["draws"][p["draws"][f["draw"]]["key"]]
        for inst in meta["instances"]:
            assert got[str(inst["id"] + 1)] == inst["storey"], (f["key"], inst["id"], inst["kind"])
            checked[inst["kind"]] += 1
    assert set(checked) == {"element", "prop", "clutter"} and sum(checked.values()) > 4000


def test_table_names_the_plan_sha256(tmp_path, monkeypatch):
    p = aksam()
    with open(os.path.join(PLANS_DIR, PLAN + ".json.sha256"), "rb") as f:
        real = f.read().decode("ascii").strip()
    monkeypatch.setattr(PL, "PLANS_DIR", str(tmp_path / "plans"))
    path = PL.write_plan(p)                             # the bytes of the real plan file
    with open(path, "rb") as f:
        data = f.read()
    t = table()
    assert list(t) == list(ST.TABLE_KEYS) == ["format", "plan_sha256", "frames", "draws"]
    assert t["format"] == ST.FORMAT == "samedata-storeys/1"
    assert t["plan_sha256"] == hashlib.sha256(data).hexdigest() == real
    assert list(t["frames"].items()) == [(f["key"], f["camera_storey"]) for f in p["frames"]]
    out = ST.write_table(PLAN)
    assert out == os.path.join(str(tmp_path / "plans"), PLAN + ".storeys.json")
    with open(out, "rb") as f:
        written = f.read()
    assert written == ST.table_bytes(t) and b"\r" not in written and written.endswith(b"\n")
    assert json.loads(written) == t
    assert max(len(line) for line in written.splitlines()) <= 120
    q = aksam()
    q["frames"][0]["exposure"] *= 2                     # another plan of the same draws
    assert ST.storey_table(q)["plan_sha256"] == PL.sha256(PL.plan_bytes(q)) != real


def test_existing_table_is_refused(tmp_path, monkeypatch):
    p = aksam()
    folder = tmp_path / "plans"
    monkeypatch.setattr(PL, "PLANS_DIR", str(folder))
    PL.write_plan(p)
    path = ST.write_table(PLAN)
    with open(path, "rb") as f:
        before = f.read()
    made = ST.storey_table

    def no_table(*args, **kwargs):
        raise AssertionError("a table was made although its file exists")

    monkeypatch.setattr(ST, "storey_table", no_table)
    with pytest.raises(FileExistsError, match="storeys"):
        ST.write_table(PLAN)
    other = copy.deepcopy(p)
    other["name"] = "t2"
    PL.write_plan(other)
    (folder / "t2.storeys.json").write_bytes(b"{}\n")  # a file of that name, whoever wrote it
    with pytest.raises(FileExistsError):
        ST.write_table("t2")
    monkeypatch.setattr(ST, "storey_table", made)
    monkeypatch.setattr(os.path, "lexists", lambda _path: False)    # the file appears after the check
    with pytest.raises(FileExistsError):
        ST.write_table(PLAN)
    monkeypatch.undo()
    with open(path, "rb") as f:
        assert f.read() == before
    assert (folder / "t2.storeys.json").read_bytes() == b"{}\n"


def test_write_table_takes_a_plain_plan_name(tmp_path, monkeypatch):
    monkeypatch.setattr(PL, "PLANS_DIR", str(tmp_path / "plans"))

    def no_read(*args, **kwargs):
        raise AssertionError("a plan was read for a name that is not plain")

    monkeypatch.setattr(PL, "read_plan", no_read)
    for name in ("../aksam1212", os.path.join(PLANS_DIR, PLAN + ".json"), "a.b", ""):
        with pytest.raises(ValueError, match="plain"):
            ST.write_table(name)
    assert not (tmp_path / "plans").exists()


def test_main_writes_the_table(tmp_path, monkeypatch, capsys):
    p = aksam()
    monkeypatch.setattr(PL, "PLANS_DIR", str(tmp_path / "plans"))
    PL.write_plan(p)
    assert ST.main(["--plan", PLAN]) == 0
    path = tmp_path / "plans" / (PLAN + ".storeys.json")
    assert path.read_bytes() == ST.table_bytes(table())
    out = capsys.readouterr().out
    assert PLAN + ".storeys.json" in out and f"{len(p['frames'])} frames" in out and f"{len(p['draws'])} draws" in out
