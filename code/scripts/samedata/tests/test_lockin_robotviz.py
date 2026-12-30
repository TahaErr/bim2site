"""Tests of scripts/samedata/lockin_robotviz.py on a synthetic storey (CPU, seconds; no real frame, crop or label).

The synthetic storey is built the way robot_tours.load_storey builds a real one (course OccupancyGrid, snapped
viewpoints, a symmetric Dijkstra matrix over start and view nodes), with distinctive fake codes so the no-code scan
can be tested. Every output goes to pytest's tmp_path; nothing is logged.
"""
from __future__ import annotations

import json
import os
import shutil
import sys

import numpy as np
import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
_SAMEDATA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SAMEDATA not in sys.path:
    sys.path.insert(0, _SAMEDATA)

import lockin_robotviz as L  # noqa: E402
import robot_tours as RT  # noqa: E402
import robot as R  # noqa: E402  (scripts/cmp728, put on sys.path by robot_tours)

CLS = RT.CLASSES


def _box(cx, cy, hx, hy):
    return [(cx - hx, cy - hy), (cx + hx, cy - hy), (cx + hx, cy + hy), (cx - hx, cy + hy)]


ELS = {"GUIDQQ01": _box(4.0, 4.0, 0.3, 0.3), "GUIDQQ02": _box(10.0, 4.0, 0.3, 0.3),
       "GUIDQQ03": _box(7.0, 1.0, 0.6, 0.15), "GUIDQQ04": _box(7.0, 6.6, 0.3, 0.3)}
VIEWS = {"GUIDQQ01": [(2.4, 4.0), (4.0, 2.3), (4.0, 5.7)], "GUIDQQ02": [(11.6, 4.0), (10.0, 2.3), (10.0, 5.7)],
         "GUIDQQ03": [(7.0, 2.7), (5.4, 2.4)]}
PROBS = {"GUIDQQ01": [[0.9, 0.05, 0.05], [0.6, 0.3, 0.1], [0.5, 0.4, 0.1]],
         "GUIDQQ02": [[0.2, 0.5, 0.3], [0.1, 0.8, 0.1], [0.3, 0.6, 0.1]],
         "GUIDQQ03": [[0.3, 0.3, 0.4], [0.1, 0.1, 0.8]]}
LABEL = {"GUIDQQ01": "dokulmus", "GUIDQQ02": "kalipta", "GUIDQQ03": "filiz"}


def synth_plan(test: str = "synthA", single: bool = False) -> dict:
    """single: add GUIDQQ05 with one candidate view whose confidence (0.4) is below every tested threshold."""
    storey = 1 if test == "synthA" else 2
    els, vws, prb, lab = dict(ELS), dict(VIEWS), dict(PROBS), dict(LABEL)
    if single:
        els["GUIDQQ05"], vws["GUIDQQ05"] = _box(2.0, 6.6, 0.3, 0.3), [(2.0, 5.0)]
        prb["GUIDQQ05"], lab["GUIDQQ05"] = [[0.4, 0.35, 0.25]], "kalipta"
    grid = R.OccupancyGrid(list(els.values()), [(0, 0), (14, 0), (14, 8), (0, 8)])
    views, preds, n = [], {}, 0
    for e, pts in vws.items():
        cx, cy = np.mean(els[e], axis=0)
        for k, (x, y) in enumerate(pts):
            n += 1
            code = f"QZ{storey}{n:03d}"
            q = grid.snap_to_free((x, y), RT.SNAP)
            assert q is not None
            views.append({"code": code, "element": e, "xy": (x, y), "psi": float(np.arctan2(cy - y, cx - x)),
                          "snap": (float(q[0]), float(q[1])), "feats": [0.3 + 0.1 * k, 0.3, 1.0, 0.1, 0.1, 0.0]})
            preds[code] = prb[e][k]
    starts = [tuple(float(v) for v in grid.snap_to_free(p, 2.0)) for p in ((1.0, 1.0), (7.0, 4.0), (13.0, 7.0))]
    cells = [tuple(grid.world_to_cell(s)) for s in starts] + [tuple(grid.world_to_cell(v["snap"])) for v in views]
    D, _ = grid.dijkstra(cells)
    _, node = grid.free_graph()
    Dm = D[:, np.array([node[r, c] for r, c in cells])]
    Dm = np.minimum(Dm, Dm.T)
    S = {"test": test, "plan": "PLANQQ", "tags": [""], "grid": grid, "views": views, "el_label": lab,
         "starts": starts, "D": Dm, "dropped": {}, "storey": str(storey),
         "preds": {f: {a: dict(preds) for a in ("isaac_varied", "sim25d")} for f in ("vlm", "dino")}}
    tokens = {test, "PLANQQ", "Kat_", "bim_s"} | {v["code"] for v in views} | set(els)
    return {"test": test, "S": S, "st": RT.Storey(S), "storey": storey,
            "els": [{"guid": g, "corners": c} for g, c in els.items()], "half_fov": 0.78, "tokens": tokens}


def synth_plan_single(test: str = "synthA") -> dict:
    return synth_plan(test, single=True)


FIT = {"mean": [0.0] * 6, "scale": [1.0] * 6, "coef": [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0], "intercept": 0.0, "tau": 0.7}


def synth_tours(tmp_path, tau_sim=None, perturb=0.0, fit=None, loader=synth_plan) -> str:
    """A tours file in robot_tours' format whose numbers come from the same machinery (rounded like the file)."""
    plans = [loader("synthA"), loader("synthB")]
    models = {}
    for model in ("vlm/isaac_varied", "dino/sim25d"):
        summ = {}
        for pol in ("R", "H") + (("Q",) if fit else ()):
            got = L.recompute(plans, model, pol, fit if pol == "Q" else None, (0.0, 0.7, 1.0))
            for tau, g in got.items():
                summ[L.op_key(pol, tau)] = {"accuracy": round(g["accuracy"] + perturb, 4),
                                            "macro_f1": round(g["macro_f1"], 4),
                                            "length_m": round(float(sum(g["length_per_storey_m"])), 1),
                                            "length_per_storey_m": [round(v, 1) for v in g["length_per_storey_m"]],
                                            "views_per_element": round(g["views_per_element"], 3),
                                            "accuracy_ci95": [0.1, 0.9]}
        models[model] = {"tau_sim": tau_sim, "summary": summ,
                         "paired": {"H@0 - R@0": {"diff": 0.01, "ci95": [-0.02, 0.04]},
                                    "R@1 - R@0": {"diff": 0.05, "ci95": [0.01, 0.09]}}}
    path = os.path.join(str(tmp_path), "tours_synth.json")
    with open(path, "wb") as fh:
        fh.write(json.dumps({"format": "robot-tours/1", "protocol": RT.PROTOCOL, "tests": ["synthA", "synthB"],
                             "storeys": [], "simfit": tau_sim is not None, "taus": [0.0, 0.7, 1.0],
                             "seeds": [0, 1, 2], "boot": 2000, "models": models}).encode("utf-8"))
    return path


# ------------------------------------------------------------------------------------------------ helpers
def test_numbers_and_names():
    assert L.tr_num(149.65, 1) == "149,7"
    assert L.tr_num(0.9, 3, strip=True) == "0,9"
    assert L.tr_num(0.83412, 3, strip=True) == "0,834"
    assert L.op_key("R", 0.0) == "R@0" and L.op_key("Q", 0.83412) == "Q@0.83412"
    assert L.parse_op("Q@0.83412") == ("Q", 0.83412)
    assert L.fig_tag("R", 0, 0, 0.0, "vlm/isaac_varied") == "R0_tau0"
    assert L.fig_tag("H", 0, 2, 0.7, "vlm/isaac_varied") == "H0_start2_tau0.7_vlm-isaac_varied"
    assert L.model_name("dino/isaac_even_nosite") == "DINOv2 başlığı, Isaac Sim, eşit ışık, şantiye öğeleri yok"
    assert L.ARM_NAME["sim25d_nosite"] == "2,5-B, şantiye öğeleri yok"


def test_assert_clean():
    L.assert_clean(["1. kat: A* denetim turu"], {"QZ1001", "Kat_"})
    with pytest.raises(SystemExit):
        L.assert_clean(["görüntü QZ1001"], {"QZ1001"})
    with pytest.raises(SystemExit):
        L.assert_clean(["a \u2013 b"], set())
    assert L.svg_texts(b'<svg><text x="1">1. kat</text><path d="M 0 0"/></svg>') == ["1. kat"]


# ------------------------------------------------------------------------------------------------ tours
def test_trace_equals_storey_run():
    P = synth_plan()
    st, probs = P["st"], P["S"]["preds"]["vlm"]["isaac_varied"]
    for pol, seeds in (("R", (0, 1, 2)), ("H", (0,))):
        for seed in seeds:
            for start in (0, 1, 2):
                for tau in (0.0, 0.7, 1.0):
                    tr = L.trace(st, probs, pol, seed, start, None, tau)
                    assert L.check_trace(st, probs, pol, seed, start, None, tau, tr)["equal_to_storey_run"]
                    assert len(tr["passes"][0]["nodes"]) - 1 == len(st.els)
                    assert tr["passes"][0]["nodes"][0] == start
                    views = sum(len(p["nodes"]) - 1 for p in tr["passes"])
                    assert views == sum(len(v) for v in tr["taken"].values())
                    if tau == 0.0:
                        assert len(tr["passes"]) == 1
    tr = L.trace(st, probs, "R", 0, 0, None, 1.0)                 # tau 1: every element takes all it can
    assert {e: len(v) for e, v in tr["taken"].items()} == {e: min(3, len(v)) for e, v in VIEWS.items()}


def test_leg_paths_match_tour_matrix():
    P = synth_plan()
    tr = L.trace(P["st"], P["S"]["preds"]["vlm"]["isaac_varied"], "R", 0, 0, None, 1.0)
    for ps in tr["passes"]:
        legs = L.leg_paths(P["S"], ps["nodes"])
        assert len(legs) == len(ps["nodes"]) - 1
        assert sum(lg["plan_m"] for lg in legs) == pytest.approx(ps["length"], abs=1e-9)
        for lg, a, b in zip(legs, ps["nodes"][:-1], ps["nodes"][1:]):
            assert lg["graph_m"] == pytest.approx(lg["plan_m"], abs=1e-9)
            assert np.allclose(lg["xy"][0], L.node_xy(P["S"], a)) and np.allclose(lg["xy"][-1], L.node_xy(P["S"], b))
            assert lg["drawn_m"] <= lg["graph_m"] + 1e-9


def test_drive_reaches_every_goal():
    P = synth_plan()
    tr = L.trace(P["st"], P["S"]["preds"]["vlm"]["isaac_varied"], "R", 0, 0, None, 1.0)
    drv = L.drive(P, tr)
    assert all(c["captured"] == c["goals"] and c["collisions"] == 0 and c["order_matches_plan"]
               for c in drv["checks"])
    assert len(drv["events"]) == sum(len(p["nodes"]) - 1 for p in tr["passes"])
    assert np.all(np.diff(drv["traj"]["t"]) > 0)
    assert set(drv["traj"]["pass"].tolist()) == set(range(len(tr["passes"])))


def test_file_check_accepts_and_refuses(tmp_path):
    plans = [synth_plan("synthA"), synth_plan("synthB")]
    tours = json.load(open(synth_tours(tmp_path), encoding="utf-8"))
    summ = tours["models"]["vlm/isaac_varied"]["summary"]
    out = L.file_check(plans, "vlm/isaac_varied", "R", None, (0.0, 0.7), summ)
    assert out["R@0"]["ok"] and out["R@0.7"]["ok"]
    summ["R@0.7"]["accuracy"] += 0.001
    with pytest.raises(SystemExit):
        L.file_check(plans, "vlm/isaac_varied", "R", None, (0.0, 0.7), summ)


# ------------------------------------------------------------------------------------------------ commands
def test_figures_pass1_then_refuse(tmp_path):
    tours = synth_tours(tmp_path)
    out = os.path.join(str(tmp_path), "fig")
    meta = L.cmd_figures(tours, out_dir=out, loader=synth_plan, log=False)
    names = sorted(os.listdir(out))
    assert names == ["plan_1_R0_tau0.png", "plan_1_R0_tau0.svg", "plan_2_R0_tau0.png", "plan_2_R0_tau0.svg",
                     "plan_R0_tau0.json"]
    assert open(os.path.join(out, names[0]), "rb").read(8) == b"\x89PNG\r\n\x1a\n"
    svg = open(os.path.join(out, names[1]), "rb").read()
    assert b"\r" not in svg and "1. kat: A* denetim turu".encode("utf-8") in svg
    tokens = synth_plan("synthA")["tokens"] | synth_plan("synthB")["tokens"]
    assert not [t for t in L.svg_texts(svg) for k in tokens if k in t]
    for s in meta["storeys"]:
        assert s["figure"]["layout"] == {"outside_canvas": [], "over_map": [], "overlapping": []}
        assert s["figure"]["label_overlaps_rendered"] == 0
        assert all(c["collisions"] == 0 for c in s["drive"])
    side = json.load(open(os.path.join(out, "plan_R0_tau0.json"), encoding="utf-8"))
    assert side["file_check"]["R@0"]["ok"] and side["tau"] == 0.0
    with pytest.raises(SystemExit):
        L.cmd_figures(tours, out_dir=out, loader=synth_plan, log=False)


def test_figures_sim_threshold_and_unknown_point(tmp_path):
    tours = synth_tours(tmp_path, tau_sim=0.7)
    out = os.path.join(str(tmp_path), "fig")
    meta = L.cmd_figures(tours, out_dir=out, loader=synth_plan, log=False)
    assert meta["tau"] == 0.7 and meta["tau_from_sim"]
    assert os.path.exists(os.path.join(out, "plan_1_R0_tau0.7_vlm-isaac_varied.svg"))
    assert any("benzetimden öğrenilen güven eşiği 0,7" in t for s in meta["storeys"] for t in s["text"])
    for s in meta["storeys"]:
        assert s["figure"]["layout"]["outside_canvas"] == [] and s["figure"]["layout"]["over_map"] == []
    with pytest.raises(SystemExit):
        L.cmd_figures(tours, tau="0.8", out_dir=os.path.join(str(tmp_path), "f2"), loader=synth_plan, log=False)
    os.makedirs(tmp_path / "p")
    bad = synth_tours(tmp_path / "p", tau_sim=0.7, perturb=0.01)
    with pytest.raises(SystemExit):
        L.cmd_figures(bad, out_dir=os.path.join(str(tmp_path), "f3"), loader=synth_plan, log=False)


def test_policy_q_with_simfit(tmp_path):
    simfit = os.path.join(str(tmp_path), "simfit.json")
    with open(simfit, "wb") as fh:
        fh.write(json.dumps({"fits": {"vlm/isaac_varied": FIT, "dino/sim25d": FIT}}).encode("utf-8"))
    tours = synth_tours(tmp_path, tau_sim=0.7, fit=FIT)
    out = os.path.join(str(tmp_path), "fig")
    meta = L.cmd_figures(tours, policy="Q", out_dir=out, loader=synth_plan, simfit_path=simfit, log=False)
    assert meta["file_check"]["Q@0"]["ok"] and meta["file_check"]["Q@0.7"]["ok"]
    assert os.path.exists(os.path.join(out, "plan_2_Q0_tau0.7_vlm-isaac_varied.png"))
    assert any("bakış kalitesi" in t for s in meta["storeys"] for t in s["text"])
    with pytest.raises(SystemExit):                                # Q without the simulator fit
        L.cmd_figures(tours, policy="Q", out_dir=os.path.join(str(tmp_path), "f2"), loader=synth_plan,
                      simfit_path=os.path.join(str(tmp_path), "none.json"), log=False)
    if shutil.which("ffmpeg"):
        m = L.cmd_video("synthB", policy="Q", tau="sim", seconds=0.8, fps=10, out_dir=out, loader=synth_plan,
                        simfit_path=simfit, log=False)
        assert m["tau"] == 0.7 and os.path.exists(os.path.join(out, "tour_2_Q0_tau0.7_vlm-isaac_varied.mp4"))


def test_figure_refused_when_a_code_would_show(tmp_path):
    def leaky(test):
        P = synth_plan(test)
        P["tokens"] = P["tokens"] | {"denetim turu"}          # pretend this title text were an internal code
        return P
    with pytest.raises(SystemExit):
        L.cmd_figures(synth_tours(tmp_path), out_dir=os.path.join(str(tmp_path), "fig"), loader=leaky, log=False)
    assert not os.path.exists(os.path.join(str(tmp_path), "fig"))


def test_summary_tables_and_names(tmp_path):
    tours = synth_tours(tmp_path, tau_sim=0.7)
    meta = L.cmd_summary(tours, out_dir=str(tmp_path), storey_of=lambda t: "1. kat", log=False)
    assert os.path.exists(os.path.join(str(tmp_path), "robot_summary_sim.json"))
    assert len(meta["rows"]) == 2 * 6
    r = [x for x in meta["rows"] if x["family"] == "vlm" and x["op"] == "R@0.7"][0]
    assert r["tau_from_sim"] and r["accuracy_ci95"] == [0.1, 0.9] and r["arm_name"] == "Isaac Sim, çeşitli ışık"
    groups = {(x["family"], x["op_group"]) for x in meta["family_over_arms"]}
    assert ("vlm", "R@sim") in groups and ("vlm", "R@0.7") in groups and ("dino", "H@sim") in groups
    pf = {(x["family"], x["contrast_group"]): x for x in meta["paired_family_over_arms"]}
    assert pf[("vlm", "R@1 - R@0")]["arms_ci_above_0"] == 1 and pf[("vlm", "H@0 - R@0")]["arms_ci_above_0"] == 0
    assert meta["drive_confirmation"]["files"] == [] and "only the drawn tours" in \
        meta["drive_confirmation"]["statement"] and all(x["drive"] is None for x in meta["rows"])
    assert [x["contrast_groups"] for x in meta["paired"] if x["contrast"] == "R@1 - R@0"][0] == ["R@1 - R@0"]
    with pytest.raises(SystemExit):
        L.cmd_summary(tours, out_dir=str(tmp_path), storey_of=lambda t: "1. kat", log=False)
    os.makedirs(tmp_path / "plain")
    L.cmd_summary(synth_tours(tmp_path / "plain"), out_dir=str(tmp_path / "plain"), storey_of=lambda t: "1. kat",
                  log=False)
    assert os.path.exists(tmp_path / "plain" / "robot_summary.json")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_video_frames_and_names(tmp_path):
    out = str(tmp_path)
    meta = L.cmd_video("synthA", seconds=1.0, fps=10, out_dir=out, loader=synth_plan, log=False)
    assert os.path.exists(os.path.join(out, "tour_1.mp4")) and os.path.exists(os.path.join(out, "tour_1.json"))
    assert meta["video"]["frames"] == 10 and meta["video"]["size"] == [1280, 720]
    assert meta["video"]["layout_last_frame"] == {"outside_canvas": [], "over_map": [], "overlapping": []}
    if meta["video"]["ffprobe"] is not None:
        assert meta["video"]["ffprobe"]["frames"] == 10 and meta["video"]["ffprobe"]["codec"] == "h264"
    assert not [f for f in os.listdir(out) if f.endswith(".part")]
    with pytest.raises(SystemExit):
        L.cmd_video("synthA", seconds=1.0, fps=10, out_dir=out, loader=synth_plan, log=False)
    m2 = L.cmd_video("synthA", tau="0.7", seconds=1.0, fps=10, out_dir=out, loader=synth_plan, log=False)
    assert os.path.exists(os.path.join(out, "tour_1_R0_tau0.7_vlm-isaac_varied.mp4"))
    assert m2["video"]["views"] > m2["video"]["elements"]


# ------------------------------------------------------------------------------------------------ fixes of 20 Dec
def _model(tau_sim, ops, paired):
    v = {"accuracy": 0.9, "accuracy_ci95": [0.8, 0.95], "macro_f1": 0.8, "length_m": 100.0,
         "length_per_storey_m": [100.0], "views_per_element": 1.0}
    return {"tau_sim": tau_sim, "summary": {op: dict(v) for op in ops}, "paired": paired}


def test_summary_sim_tau_equal_to_a_fixed_tau_counts_in_both_groups():
    """Review finding 1: an arm whose simulator threshold is 1.0 must count in 'R@1 - R@0' and 'R@sim - R@0'."""
    fixed = ["R@0", "R@0.7", "R@1", "H@0", "H@0.7", "H@1"]
    tours = {"taus": [0.0, 0.7, 1.0], "storeys": [], "models": {
        "vlm/isaac_varied": _model(1.0, fixed, {"H@0 - R@0": {"diff": 0.0, "ci95": [-0.01, 0.01]},
                                                "R@1 - R@0": {"diff": 0.02, "ci95": [0.01, 0.03]}}),
        "vlm/sim25d": _model(0.83, fixed + ["R@0.83", "H@0.83"],
                             {"H@0 - R@0": {"diff": 0.0, "ci95": [-0.01, 0.01]},
                              "R@1 - R@0": {"diff": 0.03, "ci95": [0.01, 0.05]},
                              "R@0.83 - R@0": {"diff": 0.01, "ci95": [-0.01, 0.03]}})}}
    out = L.summarize(tours, storey_of=lambda t: "1. kat")
    rows = {(x["family"], x["op_group"]): x for x in out["family_over_arms"]}
    assert rows[("vlm", "R@1")]["n_arms"] == 2 and rows[("vlm", "R@sim")]["n_arms"] == 2
    assert rows[("vlm", "R@sim")]["tau"]["min"] == 0.83 and rows[("vlm", "R@sim")]["tau"]["max"] == 1.0
    pf = {(x["family"], x["contrast_group"]): x for x in out["paired_family_over_arms"]}
    assert pf[("vlm", "R@1 - R@0")]["n_arms"] == 2 and pf[("vlm", "R@1 - R@0")]["arms_ci_above_0"] == 2
    assert pf[("vlm", "R@sim - R@0")]["n_arms"] == 2 and pf[("vlm", "R@sim - R@0")]["arms_ci_above_0"] == 1
    assert pf[("vlm", "R@sim - R@0")]["diff"]["mean"] == pytest.approx(0.015)
    groups = {(x["arm"], x["contrast"]): x["contrast_groups"] for x in out["paired"]}
    assert groups[("isaac_varied", "R@1 - R@0")] == ["R@sim - R@0", "R@1 - R@0"]
    assert groups[("sim25d", "R@1 - R@0")] == ["R@1 - R@0"] and groups[("sim25d", "R@0.83 - R@0")] == ["R@sim - R@0"]
    assert pf[("vlm", "H@0 - R@0")]["n_arms"] == 2
    assert L.op_groups("R@1", {"R@1", "H@1"}, {0.0, 1.0}) == ["R@sim", "R@1"]
    assert L.op_groups("R@0.83", {"R@0.83"}, {0.0, 1.0}) == ["R@sim"] and L.op_groups(" H@0", set(), set()) == ["H@0"]


def test_reinspection_counts_keep_single_view_elements():
    """Review finding 2: a below-threshold element with one view is counted and named, never hidden by 'yok'."""
    P = synth_plan_single()
    st, probs = P["st"], P["S"]["preds"]["vlm"]["isaac_varied"]
    tr = L.trace(st, probs, "H", 0, 0, None, 0.45)       # H first views: 0.5, 0.6, 0.8 and the single view 0.4
    c = L.reinsp_counts(st, probs, tr, 0.45)
    assert len(tr["passes"]) == 1
    assert (c["below_first_view"], c["reinspected"], c["single_view_kept"], c["extra_views"]) == (1, 0, 1, 0)
    lines = L.reinsp_lines(c, tr["passes"][0]["length"], tr["length"])
    assert lines == ["İlk bakışta eşiğin altında 1 eleman; tek bakışı olduğundan yeniden bakılamadı"]
    assert not any("yok" in t for t in lines)
    tr = L.trace(st, probs, "H", 0, 0, None, 0.7)        # below: 0.5, 0.6 (three views each) and 0.4 (one view)
    c = L.reinsp_counts(st, probs, tr, 0.7)
    assert (c["below_first_view"], c["reinspected"], c["single_view_kept"]) == (3, 2, 1)
    assert c["extra_views"] == sum(len(p["nodes"]) - 1 for p in tr["passes"][1:]) >= 2
    assert c["below_after_last_view"] >= 1
    lines = L.reinsp_lines(c, tr["passes"][0]["length"], tr["length"])
    assert lines[0].startswith("İlk bakışta eşiğin altında 3 eleman: 2 elemana yeniden bakıldı (")
    assert lines[1] == "Tek bakışı olan 1 eleman yeniden bakılamadı"
    tr = L.trace(st, probs, "H", 0, 0, None, 0.3)
    c = L.reinsp_counts(st, probs, tr, 0.3)
    assert c["below_first_view"] == 0
    assert L.reinsp_lines(c, 1.0, 1.0) == ["İlk bakışta eşiğin altında kalan eleman yok"]
    assert L.reinsp_lines({"below_first_view": 2, "reinspected": 0, "single_view_kept": 2}, 1.0, 1.0) == [
        "İlk bakışta eşiğin altında 2 eleman; tek bakışları olduğundan yeniden bakılamadı"]


def test_figures_name_single_view_elements(tmp_path):
    tours = synth_tours(tmp_path, tau_sim=0.7, loader=synth_plan_single)
    out = os.path.join(str(tmp_path), "fig")
    meta = L.cmd_figures(tours, policy="H", out_dir=out, loader=synth_plan_single, log=False)
    assert meta["tau"] == 0.7 and meta["tau_from_sim"]
    for s in meta["storeys"]:
        c = s["reinspection"]
        assert (c["below_first_view"], c["reinspected"], c["single_view_kept"]) == (3, 2, 1)
        assert any(t.startswith("İlk bakışta eşiğin altında 3 eleman: 2 elemana") for t in s["text"])
        assert "Tek bakışı olan 1 eleman yeniden bakılamadı" in s["text"]
        assert s["figure"]["layout"] == {"outside_canvas": [], "over_map": [], "overlapping": []}
    side = json.load(open(os.path.join(out, "plan_H0_tau0.7_vlm-isaac_varied.json"), encoding="utf-8"))
    assert side["storeys"][0]["reinspection"]["single_view_kept"] == 1


def test_drive_command_confirms_every_tour_and_shares_runs(tmp_path):
    """Review finding 3: run_tour over every tour of the headline operating points, each distinct pass once."""
    tours = synth_tours(tmp_path)
    out = str(tmp_path)
    meta = L.cmd_drive(tours, out_dir=out, loader=synth_plan, log=False)
    assert os.path.exists(os.path.join(out, "robot_drive.json"))
    t = meta["totals"]
    assert t["tours"] == 2 * (9 + 3 + 9) * 2                 # models x (R@0, H@0, R@1 draws) x storeys
    assert t["all_confirmed"] and t["collisions_unique"] == 0 and t["skipped_in_plan"] == 0
    assert t["captured_unique"] == t["goals_unique"]
    assert t["unique_runs"] < t["passes_driven"] and meta["file_check_ok"]
    assert meta["ops_covered"] == ["R@0", "R@1", "H@0"]
    assert sum(x["used_by_tours"] for x in meta["runs"]) == t["passes_driven"]
    assert len([x for x in meta["runs"] if x["pass"] == 1]) <= 2 * (3 * 3 + 3)   # pass 1 shared across models
    bmo = {(x["model"], x["op"]): x for x in meta["by_model_op"]}
    assert bmo[("vlm/isaac_varied", "R@0")]["tours"] == 18 and bmo[("dino/sim25d", "H@0")]["tours"] == 6
    tm = [x for x in meta["tours"] if x["model"] == "vlm/isaac_varied" and x["op"] == "R@1" and x["seed"] == 0
          and x["start"] == 0 and x["storey"] == "1. kat"]
    assert len(tm) == 1
    P = synth_plan("synthA")
    drv = L.drive(P, L.trace(P["st"], P["S"]["preds"]["vlm"]["isaac_varied"], "R", 0, 0, None, 1.0))
    keys = [k for k in drv["checks"][0] if k != "pass"]
    assert [{k: meta["runs"][j][k] for k in keys} for j in tm[0]["runs"]] == \
        [{k: c[k] for k in keys} for c in drv["checks"]]
    with pytest.raises(SystemExit):
        L.cmd_drive(tours, out_dir=out, loader=synth_plan, log=False)
    with pytest.raises(SystemExit):
        L.cmd_drive(tours, out_dir=out, out="other.json", loader=synth_plan, workers=2, log=False)
    summ = L.cmd_summary(tours, out_dir=out, storey_of=lambda x: "1. kat", log=False)
    dc = summ["drive_confirmation"]
    assert dc["all_confirmed"] and dc["rows_driven"] == 6 and dc["files"][0]["same_tours_file"]
    assert "R@0, R@1, H@0" in dc["statement"] and "6 of 12 rows" in dc["statement"]
    r = {(x["family"], x["op"]): x["drive"] for x in summ["rows"]}
    assert r[("vlm", "R@0")]["tours"] == 18 and r[("vlm", "R@0")]["confirmed"] == 18 and r[("vlm", "R@0.7")] is None


def test_drive_sim_file_ops_and_worker_job(tmp_path):
    tours = synth_tours(tmp_path, tau_sim=0.7)
    meta = L.cmd_drive(tours, out_dir=str(tmp_path), loader=synth_plan, log=False)
    assert os.path.exists(os.path.join(str(tmp_path), "robot_drive_sim.json")) and meta["simfit"]
    assert meta["ops"]["vlm/isaac_varied"] == ["R@0", "R@0.7", "R@1", "H@0", "H@0.7"]
    assert meta["ops_covered"] == ["R@0", "R@0.7", "R@1", "R@sim", "H@0", "H@0.7", "H@sim"]
    assert meta["totals"]["all_confirmed"]
    m = json.load(open(tours, encoding="utf-8"))["models"]["vlm/isaac_varied"]
    m["tau_sim"] = 0.70000001                                  # an unrounded simulator threshold keeps its value
    assert L.drive_ops(m, "paired")["R@0.7"] == 0.70000001
    assert len(L.drive_ops(m, "all")) == 6
    P = synth_plan("synthB")
    tr = L.trace(P["st"], P["S"]["preds"]["vlm"]["isaac_varied"], "R", 1, 2, None, 1.0)
    pose = tuple(float(v) for v in L.node_xy(P["S"], 2)) + (0.0,)
    fp = L.storey_fingerprint(P["S"])
    assert fp == L.storey_fingerprint(synth_plan("synthB")["S"]) != L.storey_fingerprint(synth_plan_single()["S"])
    L._WORKER["synthB"] = (P["S"], fp)
    try:
        assert L._worker_job(("synthB", pose, tr["passes"][0]["nodes"])) == \
            L._pass_result(P["S"], pose, tr["passes"][0]["nodes"]) + (fp,)
    finally:
        L._WORKER.pop("synthB")
