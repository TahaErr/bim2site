"""Tests of scripts/samedata/lockin_posenoise_geo2.py (unclipped window IoU of the pose-noise levels). CPU, seconds.

Synthetic level rows under pytest's tmp_path (lockin_posenoise's output root is pointed there and both LOG.md lines
are switched off); one read-only check on the real level rows.json files when they exist (numbers only).
"""
from __future__ import annotations

import json
import os
import sys

import pytest

_SAMEDATA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SAMEDATA not in sys.path:
    sys.path.insert(0, _SAMEDATA)

import lockin_posenoise as P  # noqa: E402
import lockin_posenoise_geo2 as G  # noqa: E402

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
WH = [100, 100]
REAL_OUT = P.OUT


def _point_out(mp, root) -> None:
    mp.setattr(P, "LOCKIN", str(root))
    mp.setattr(P, "OUT", os.path.join(str(root), "posenoise"))
    mp.setattr(P, "SCORE_OUT", os.path.join(str(root), "posenoise_s123.json"))
    mp.setattr(P, "LOG", False)
    mp.setattr(G, "LOG", False)


def _row(code, test, win, orig, status="ok", level=1):
    """A level row as lockin_posenoise.cut_row writes it (the fields the two geometry summaries read)."""
    r = {"code": code, "test": test, "level": level, "status": status, "frame_wh": WH, "window": win,
         "window_original": orig, "dt_m": [0.1, 0.0, 0.0], "rot_deg": 1.0, "in_view_rule": True,
         "selected_from_pose": True, "first_target": True, "iou_with_original": 0.0, "iou_unclipped": None,
         "true_box_share": 0.0}
    if win is not None:
        r["iou_unclipped"] = P.window_iou(win, orig)
    if status == "ok":
        r["iou_with_original"] = P.window_iou(P.clip_box(win, WH), P.clip_box(orig, WH))
        r["true_box_share"] = 1.0
    return r


# Original windows: A reaches beyond the frame on the left, B lies inside it.
ORIG = {"A1": [-90, 0, 10, 100], "A2": [10, 10, 60, 60], "B1": [-90, 0, 10, 100], "B2": [10, 10, 60, 60]}
TESTS = {"A1": "bim_s1", "A2": "bim_s1", "B1": "bim_s2", "B2": "bim_s2"}


def _levels():
    """Five levels: L0 the originals; L1-L4 move A1 right by 30 px (unclipped IoU 70/130 > 0.5, clipped 10/40 < 0.5)
    and, from L3 on, push B1 behind the camera and B2 out of the frame."""
    out = {}
    for k in range(5):
        rows = []
        for c, o in ORIG.items():
            if k == 0:
                rows.append(_row(c, TESTS[c], list(o), o, level=0))
            elif c == "A1":
                rows.append(_row(c, TESTS[c], [-60, 0, 40, 100], o, level=k))
            elif c == "B1" and k >= 3:
                rows.append(_row(c, TESTS[c], None, o, status="behind_camera", level=k))
            elif c == "B2" and k >= 3:
                rows.append(_row(c, TESTS[c], [120, 10, 170, 60], o, status="out_of_frame", level=k))
            else:
                rows.append(_row(c, TESTS[c], list(o), o, level=k))
        out[k] = rows
    return out


def _write_levels(levels):
    for k, rows in levels.items():
        P.write_new(os.path.join(P.level_dir(k), "rows.json"),
                    {"level": k, "code_sha256": P.sha256_file(P.__file__), "rows": rows})


@pytest.fixture
def synth(tmp_path, monkeypatch):
    _point_out(monkeypatch, tmp_path)
    monkeypatch.setattr(P, "TESTS", ("bim_s1", "bim_s2"))
    lab = {"A1": ("bim_s1", 0), "A2": ("bim_s1", 1), "B1": ("bim_s2", 2)}
    monkeypatch.setattr(P, "labels", lambda: lab)
    levels = _levels()
    _write_levels(levels)
    return levels


# ----------------------------------------------------------------------------------------------- per row
def test_unclipped_iou_rules():
    o = [10, 10, 60, 60]
    assert G.unclipped_iou(_row("X", "bim_s1", None, o, status="behind_camera")) == 0.0
    oof = _row("X", "bim_s1", [40, 10, 110, 60], o, status="out_of_frame")
    assert oof["iou_with_original"] == 0.0 and G.unclipped_iou(oof) == pytest.approx(1000 / 5000)
    ok = _row("X", "bim_s1", [20, 10, 70, 60], o)
    assert G.unclipped_iou(ok) == pytest.approx(2000 / 3000)
    for bad in (dict(ok, iou_unclipped=0.5), dict(ok, window=None), dict(ok, status="lost"),
                dict(_row("X", "bim_s1", None, o, status="behind_camera"), iou_unclipped=0.2)):
        with pytest.raises(SystemExit):
            G.unclipped_iou(bad)


def test_beyond_frame():
    assert G.beyond_frame([-1, 0, 50, 50], WH) and G.beyond_frame([0, 0, 101, 50], WH)
    assert not G.beyond_frame([0, 0, 100, 100], WH) and not G.beyond_frame(None, WH)


def test_summary_gives_both_readings():
    rows = _levels()[3]
    s = G.summary(rows)
    # A1: unclipped 70/130 (not below), clipped 10/40 (below); B1 behind camera: 0 in both; B2 out of frame: stored
    # unclipped IoU 0 here (no overlap), clipped 0.
    assert s["n"] == 4 and s["n_iou_unclipped_below_0.5"] == 2 and s["n_iou_clipped_below_0.5"] == 3
    assert s["share_iou_unclipped_below_0.5"] == 0.5 and s["share_iou_clipped_below_0.5"] == 0.75
    assert s["n_below_0.5_clipped_only"] == 1 and s["n_below_0.5_unclipped_only"] == 0
    assert s["windows_beyond_frame"] == 2 and s["original_windows_beyond_frame"] == 2
    assert s["status"] == {"ok": 2, "behind_camera": 1, "out_of_frame": 1}
    assert s["iou_unclipped_min"] == 0.0 and G.summary([]) == {"n": 0}


def test_unclipped_can_fall_below_while_clipped_does_not():
    # Both windows reach far beyond the frame and overlap little outside it but fully inside it.
    o = [-200, 0, 100, 100]
    r = _row("X", "bim_s1", [0, 0, 300, 100], o)
    assert r["iou_with_original"] == 1.0 and r["iou_unclipped"] < 0.5
    s = G.summary([r])
    assert s["n_below_0.5_unclipped_only"] == 1 and s["n_iou_clipped_below_0.5"] == 0


# ----------------------------------------------------------------------------------------------- the file
def test_cmd_on_synthetic_levels_matches_geometry_s123(synth):
    P.cmd_geometry()
    name = G.cmd()
    res = json.load(open(name, encoding="utf-8"))
    assert res["format"] == "lockin-posenoise-geometry-unclipped/1" and res["iou_bar"] == 0.5
    u, c = res["share_below_0.5_by_level"]["unclipped"], res["share_below_0.5_by_level"]["clipped"]
    assert u["all"] == [0.0, 0.0, 0.0, 0.5, 0.5] and c["all"] == [0.0, 0.25, 0.25, 0.75, 0.75]
    assert u["scored"] == [0.0, 0.0, 0.0, round(1 / 3, 4), round(1 / 3, 4)]
    assert u["bim_s2"] == [0.0, 0.0, 0.0, 1.0, 1.0] and c["bim_s1"] == [0.0, 0.5, 0.5, 0.5, 0.5]
    assert res["count_below_0.5_by_level"]["unclipped"]["all"] == [0, 0, 0, 2, 2]
    assert res["checks"]["clipped_equals_geometry_s123"] == "passed"
    assert res["checks"]["subsets_compared_with_geometry_s123"] == 5 * 4
    assert res["checks"]["lockin_posenoise_unchanged_since_cut"] is True
    assert res["inputs"]["geometry_s123_sha256"] == P.sha256_file(os.path.join(P.OUT, "geometry_s123.json"))
    main = json.load(open(os.path.join(P.OUT, "geometry_s123.json"), encoding="utf-8"))
    for k in map(str, range(5)):
        assert res["geometry"][k]["all"]["share_iou_clipped_below_0.5"] == \
            main["geometry"][k]["all"]["share_iou_below_0.5"]
    with pytest.raises(SystemExit):
        G.cmd()                                         # never overwritten
    assert open(name, "rb").read().count(b"\r") == 0


def test_cmd_without_geometry_s123(synth):
    res = G.build()
    assert res["checks"]["clipped_equals_geometry_s123"] == "geometry_s123.json absent"
    assert res["inputs"]["geometry_s123_sha256"] is None


def test_refuses_a_differing_geometry_s123(synth):
    P.cmd_geometry()
    path = os.path.join(P.OUT, "geometry_s123.json")
    js = json.load(open(path, encoding="utf-8"))
    js["geometry"]["3"]["scored"]["share_iou_below_0.5"] = 0.1
    os.replace(path, path + ".orig")
    P.write_new(path, js)
    with pytest.raises(SystemExit, match="clipped share differs"):
        G.build()


def test_refuses_bad_levels(tmp_path, monkeypatch):
    _point_out(monkeypatch, tmp_path)
    monkeypatch.setattr(P, "TESTS", ("bim_s1", "bim_s2"))
    monkeypatch.setattr(P, "labels", lambda: {})
    levels = _levels()
    del levels[4]
    _write_levels(levels)
    with pytest.raises(SystemExit, match="levels must be cut"):
        G.build()
    _write_levels({4: _levels()[4][:3]})
    with pytest.raises(SystemExit, match="other crop codes"):
        G.build()


def test_refuses_level0_without_iou_1(tmp_path, monkeypatch):
    _point_out(monkeypatch, tmp_path)
    monkeypatch.setattr(P, "TESTS", ("bim_s1", "bim_s2"))
    monkeypatch.setattr(P, "labels", lambda: {})
    levels = _levels()
    levels[0][1] = _row("A2", "bim_s1", [20, 10, 70, 60], ORIG["A2"], level=0)
    _write_levels(levels)
    with pytest.raises(SystemExit, match="level 0"):
        G.build()


# ----------------------------------------------------------------------------------------------- real rows
def test_real_levels_both_readings():
    """The real level rows (read only, numbers only): the review's recomputation over all 600 crops."""
    paths = [os.path.join(REAL_OUT, f"L{k}", "rows.json") for k in range(5)]
    if not all(os.path.exists(p) for p in paths):
        pytest.skip("real levels not cut")
    s = [G.summary(json.load(open(p, encoding="utf-8"))["rows"]) for p in paths]
    assert [x["n"] for x in s] == [600] * 5
    assert [x["share_iou_unclipped_below_0.5"] for x in s] == [0.0, 0.0, 0.0, 0.0383, 0.2567]
    assert [x["share_iou_clipped_below_0.5"] for x in s] == [0.0, 0.0, 0.0, 0.0067, 0.135]
    assert s[4]["status"] == {"ok": 598, "behind_camera": 1, "out_of_frame": 1}
