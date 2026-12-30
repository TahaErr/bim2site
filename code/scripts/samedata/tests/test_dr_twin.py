"""Tests of dr_twin.py (plan docs/superpowers/plans/2026-12-20-drone-autonomy.md, Task 4).

CPU only: no twin, no model, no image. Rendering is replaced by analytic fake renderers; the registration, sfm.json
and elements.json of the real test are read (small JSON files) for the frame and window checks.
"""
import json
import math
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dr_twin as T  # noqa: E402
import dr_world as W  # noqa: E402


# ------------------------------------------------------------------------------------------------ helpers
def _rot(a, b, c):
    """A generic rotation (Euler z-y-x), so that the synthetic twin frame is not axis-aligned."""
    ca, sa, cb, sb, cc, sc = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(c), math.sin(c)
    Rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.0]])
    Ry = np.array([[cb, 0, sb], [0, 1.0, 0], [-sb, 0, cb]])
    Rx = np.array([[1.0, 0, 0], [0, cc, -sc], [0, sc, cc]])
    return Rz @ Ry @ Rx


def _frame():
    return T.TwinFrame(W=_rot(0.7, -0.4, 1.1), z_floor=-0.4, s=3.3, theta=0.3, t=np.array([10.0, -5.0]))


def _sq(cx, cy, side):
    h = side / 2.0
    return np.array([[cx - h, cy - h], [cx + h, cy - h], [cx + h, cy + h], [cx - h, cy + h]])


def _np(x):
    return np.asarray(x)


def _pixel_rays(R_wc, fx, fy, cx, cy, width, height, window):
    """Twin-frame ray directions d (H, W, 3) with camera z = 1, and the normalised xn (H, W)."""
    x0, y0, x1, y1 = (0, 0, width, height) if window is None else window
    u = np.arange(int(x0), int(x1)) + 0.5
    v = np.arange(int(y0), int(y1)) + 0.5
    U, V = np.meshgrid(u, v)
    xn, yn = (U - cx) / fx, (V - cy) / fy
    dc = np.stack([xn, yn, np.ones_like(xn)], -1)
    return dc @ np.asarray(R_wc), xn


def room_renderer(frame, walls_x, walls_y, hole_deg=None):
    """Fake gs_render.render of an analytic plan-frame room: vertical planes x = a (walls_x) and y = b (walls_y).
    Depth is camera z in twin units; alpha 1 on a hit, 0 elsewhere; alpha 0.2 for plan azimuths in hole_deg."""
    M = frame.plan_rotation()                                 # twin direction -> plan direction (metric / s)

    def render(scene, R_wc, t, fx, fy, cx, cy, width, height, window=None, out_size=None, return_alpha=False,
               return_depth=False, **kw):
        assert out_size is None
        R_wc, t = np.asarray(R_wc, float), np.asarray(t, float)
        C_twin = -R_wc.T @ t
        C_plan = frame.twin_points_to_plan(C_twin[None])[0]
        d_twin, _ = _pixel_rays(R_wc, fx, fy, cx, cy, width, height, window)
        D = frame.s * d_twin @ M.T                            # plan metres per unit of camera z (twin units)
        best = np.full(D.shape[:2], np.inf)
        with np.errstate(divide="ignore", invalid="ignore"):
            for a in walls_x:
                tt = (a - C_plan[0]) / D[..., 0]
                best = np.where((tt > 0) & (tt < best), tt, best)
            for b in walls_y:
                tt = (b - C_plan[1]) / D[..., 1]
                best = np.where((tt > 0) & (tt < best), tt, best)
        hit = np.isfinite(best)
        alpha = hit.astype(float)
        if hole_deg is not None:
            az = np.degrees(np.arctan2(D[..., 1], D[..., 0])) % 360.0
            alpha = np.where((az >= hole_deg[0]) & (az <= hole_deg[1]), 0.2, alpha)
        depth = np.where(hit, best, 0.0)
        return {"image": np.zeros(depth.shape + (3,)), "alpha": alpha, "depth": depth}
    return render


def flat_renderer(alpha_value, depth_twin, near=None, calls=None):
    """Fake render: constant alpha and depth (twin units); `near` = (fraction of box columns, depth, box) puts nearer
    depth in the left part of the box (full-frame pixel box [x0, y0, x1, y1))."""
    def render(scene, R_wc, t, fx, fy, cx, cy, width, height, window=None, out_size=None, return_alpha=False,
               return_depth=False, **kw):
        x0, y0, x1, y1 = (0, 0, width, height) if window is None else window
        h, w = int(y1 - y0), int(x1 - x0)
        alpha = np.full((h, w), float(alpha_value))
        depth = np.full((h, w), float(depth_twin))
        if near is not None:
            frac, dn, box = near
            bx0, by0, bx1, by1 = box
            ncol = int(round(frac * (bx1 - bx0)))
            depth[by0 - y0:by1 - y0, bx0 - x0:bx0 - x0 + ncol] = dn
        if calls is not None:
            calls.append({"R_wc": np.asarray(R_wc), "t": np.asarray(t), "window": None if window is None
                          else list(window), "wh": (width, height), "f": (fx, fy, cx, cy)})
        return {"image": np.full((h, w, 3), 0.5), "alpha": alpha, "depth": depth}
    return render


def _pinhole(f=(975.5789273284468, 978.544983086457, 960.0, 540.0)):
    import croprule as CR
    return CR.Camera(*f, width=1920, height=1080)


# ------------------------------------------------------------------------------------------------ frame
def test_frame_round_trip_synthetic():
    fr = _frame()
    P = np.array([[1.0, 2.0, 0.0], [-3.5, 7.25, 1.31], [12.0, -4.0, 3.2]])
    X = fr.plan_points_to_twin(P)
    assert np.allclose(fr.twin_points_to_plan(X), P, atol=1e-12)
    R_wc, t_wc = fr.plan_to_twin(1.0, 2.0, 1.31, 0.4)
    assert np.allclose(R_wc @ R_wc.T, np.eye(3), atol=1e-12) and abs(np.linalg.det(R_wc) - 1) < 1e-12
    C = -R_wc.T @ t_wc
    assert np.allclose(C, fr.plan_points_to_twin(np.array([[1.0, 2.0, 1.31]]))[0], atol=1e-12)
    # the camera looks along the plan yaw: a point 2 m ahead projects to the principal point at depth 2 / s
    ahead = fr.plan_points_to_twin(np.array([[1.0 + 2 * math.cos(0.4), 2.0 + 2 * math.sin(0.4), 1.31]]))[0]
    xc = R_wc @ ahead + t_wc
    assert abs(xc[0]) < 1e-12 and abs(xc[1]) < 1e-12 and abs(xc[2] * fr.s - 2.0) < 1e-12


def test_plan_to_twin_reproduces_sfm_centres_50_frames():
    reg, sfm = T.load_registration(T.CLIP, T.PLAN, T.TAG)
    fr = T.frame_from_registration(reg, sfm)
    by = {p["name"]: p for p in sfm["poses"]}
    traj = sorted(reg["trajectory"], key=lambda q: q["name"])
    pick = [traj[int(round(i * (len(traj) - 1) / 49))] for i in range(50)]
    assert len({p["name"] for p in pick}) == 50
    worst_c = worst_r = 0.0
    for q in pick:
        p = by[q["name"]]
        h = fr.height_of(np.array(p["center"], float))          # the frame's own height above the floor (m)
        R_wc, t_wc = fr.plan_to_twin(q["x"], q["y"], h, math.radians(q["yaw_deg"]), math.radians(q["pitch_deg"]),
                                     math.radians(q["roll_deg"]))
        C = -R_wc.T @ t_wc
        worst_c = max(worst_c, float(np.abs(C - np.array(p["center"])).max()))
        worst_r = max(worst_r, float(np.abs(R_wc - np.array(p["R_cw"])).max()))
    assert worst_c < 1e-6
    assert worst_r < 1e-6
    # the walk's median camera height is the camera height of the test (1.31 m)
    hs = [fr.height_of(np.array(p["center"], float)) for p in sfm["poses"]]
    assert abs(float(np.median(hs)) - T.CAM_H) < 1e-9


# ------------------------------------------------------------------------------------------------ view rules
def test_occlusion_rule_rejects_30_percent_and_accepts_10_percent():
    d_col = 3.0
    box = np.full((40, 50), d_col + 0.2)
    near30, near10 = box.copy(), box.copy()
    near30.reshape(-1)[: int(0.30 * box.size)] = d_col - 1.0
    near10.reshape(-1)[: int(0.10 * box.size)] = d_col - 1.0
    ok30, s30 = T.occlusion_rule(near30, d_col)
    ok10, s10 = T.occlusion_rule(near10, d_col)
    assert not ok30 and abs(s30 - 0.30) < 1e-9
    assert ok10 and abs(s10 - 0.10) < 1e-9
    # exactly at the margin is not nearer; zero depth (nothing rendered) is not nearer
    edge = box.copy()
    edge[:20] = d_col - T.NEAR_MARGIN_M
    edge[20:] = 0.0
    assert T.occlusion_rule(edge, d_col) == (True, 0.0)
    assert T.occlusion_rule(np.zeros((0, 0)), d_col)[0] is False


def test_alpha_rule_rejects_median_08():
    assert T.alpha_rule(np.full((30, 20), 0.8)) == (False, pytest.approx(0.8))
    ok, med = T.alpha_rule(np.full((30, 20), 0.95))
    assert ok and med == pytest.approx(0.95)
    a = np.full((10, 10), 1.0)
    a.reshape(-1)[:60] = 0.5                                  # median 0.5
    assert T.alpha_rule(a)[0] is False
    assert T.alpha_rule(np.zeros((0, 3)))[0] is False


def _synthetic_view_setup():
    fr = _frame()
    cam = _pinhole()
    col = _sq(103.0, 50.0, 0.5)
    xy = np.array([100.0, 50.0])
    g = T.view_geometry(cam, col, xy)
    return fr, cam, col, xy, g


def test_take_view_counts_clear_view_and_returns_jpeg():
    fr, cam, col, xy, g = _synthetic_view_setup()
    assert g is not None and abs(g["d_col"] - 2.75) < 1e-9
    calls = []
    rec = T.take_view(None, fr, cam, col, xy, render_fn=flat_renderer(1.0, (g["d_col"] + 0.2) / fr.s, calls=calls))
    assert rec is not None
    assert rec["window"] == g["window"] and rec["crop_window"] == g["crop_window"]
    assert calls[0]["window"] == g["crop_window"]
    assert rec["jpeg"][:2] == b"\xff\xd8" and rec["alpha_median"] == 1.0 and rec["near_share"] == 0.0
    assert abs(rec["yaw"]) < 1e-12 and rec["h"] == T.CAM_H and rec["pitch"] == 0.0


def test_take_view_occlusion_and_alpha_rules_through_renders():
    fr, cam, col, xy, g = _synthetic_view_setup()
    far = (g["d_col"] + 0.2) / fr.s
    nearer = (g["d_col"] - 1.0) / fr.s
    pb = g["box_px"]
    diag = []
    assert T.take_view(None, fr, cam, col, xy, render_fn=flat_renderer(1.0, far, (0.30, nearer, pb)),
                       diag=diag) is None
    assert diag[-1]["reason"] == "occluded" and abs(diag[-1]["near_share"] - 0.30) < 0.01
    assert T.take_view(None, fr, cam, col, xy, render_fn=flat_renderer(1.0, far, (0.10, nearer, pb))) is not None
    assert T.take_view(None, fr, cam, col, xy, render_fn=flat_renderer(0.8, far), diag=diag) is None
    assert diag[-1]["reason"] == "alpha" and diag[-1]["alpha_median"] == pytest.approx(0.8)


def test_low_alpha_twin_view_never_counts():
    """Review Focus: a render far from the walk (alpha low) never gives a view."""
    fr, cam, col, xy, g = _synthetic_view_setup()
    diag = []
    assert T.take_view(None, fr, cam, col, xy, render_fn=flat_renderer(0.3, (g["d_col"] + 0.2) / fr.s),
                       diag=diag) is None
    assert diag[-1]["reason"] == "alpha"


def test_take_view_none_when_column_behind_or_outside():
    fr, cam, col, xy, g = _synthetic_view_setup()
    diag = []
    rend = flat_renderer(1.0, 1.0)
    assert T.take_view(None, fr, cam, col, xy, yaw=math.pi, render_fn=rend, diag=diag) is None
    assert diag[-1]["reason"] == "not_in_frame"
    assert T.take_view(None, fr, cam, col, xy, yaw=math.radians(60), render_fn=rend, diag=diag) is None
    assert diag[-1]["reason"] == "not_in_frame"


def test_take_view_window_equals_window_of_silhouette_for_walk_frames():
    import croprule as CR
    import realtest_loc as RL
    reg, sfm = T.load_registration(T.CLIP, T.PLAN, T.TAG)
    fr = T.frame_from_registration(reg, sfm)
    _, cam_cv, els = RL.load_view(T.CLIP, T.PLAN, T.TAG)
    cam = T.twin_camera(cam_cv)
    assert (cam.fx, cam.fy, cam.cx, cam.cy) == (cam_cv.fx, cam_cv.fy, cam_cv.cx, cam_cv.cy)
    assert cam.k1 == cam.k2 == cam.p1 == cam.p2 == 0.0 and (cam.width, cam.height) == (1920, 1080)
    cols = [e for e in els if e["class"] == "IfcColumn"]
    traj = sorted(reg["trajectory"], key=lambda q: RL.tsec(q["name"]))
    h = float(reg["cam_h_m"])
    checked = 0
    for q in traj[::40]:
        tg = RL.targets(q, h, cam, cols)
        if not tg:
            continue
        d, e, L, R = tg[0]
        want = CR.window_of(L, R, cam.width, cam.height)
        calls = []
        rec = T.take_view(None, fr, cam, e, (q["x"], q["y"]), h=h, yaw=math.radians(q["yaw_deg"]),
                          pitch=math.radians(q["pitch_deg"]), roll=math.radians(q["roll_deg"]),
                          render_fn=flat_renderer(1.0, 1e3, calls=calls))
        assert rec is not None
        assert rec["window"] == want
        P = np.r_[L, R]
        assert np.allclose(rec["box"], [P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max()], atol=1e-9)
        x0, y0, x1, y1 = want
        assert rec["crop_window"] == [max(0, x0), max(0, y0), min(1920, x1), min(1080, y1)]
        # the renderer's camera sees the column where the box says: project the silhouette in the twin frame
        K = np.asarray(e["corners"], float)
        iL, iR = CR.silhouette_corners(np.array([q["x"], q["y"]]), K, K.mean(0))
        for i, edge in ((iL, L), (iR, R)):
            Pp = np.column_stack([np.repeat(K[i][None], len(CR.Z_LEVELS), 0), CR.Z_LEVELS])
            Xc = fr.plan_points_to_twin(Pp) @ calls[0]["R_wc"].T + calls[0]["t"]
            uv = np.c_[cam.fx * Xc[:, 0] / Xc[:, 2] + cam.cx, cam.fy * Xc[:, 1] / Xc[:, 2] + cam.cy]
            assert np.abs(uv - edge).max() < 1e-6
        checked += 1
        if checked == 5:
            break
    assert checked == 5


# ------------------------------------------------------------------------------------------------ twin scan
def test_beams_from_faces_square_room():
    """Analytic faces of a 10 m square room seen from its centre (depth in twin units, s = 2)."""
    fc = T.face_camera()
    s = 2.0
    faces = []
    for k in range(4):
        depth = np.full((fc["height"], fc["width"]), 5.0 / s)    # a wall square to the face: camera z = 5 m
        faces.append({"yaw": k * math.pi / 2, "alpha": np.ones((fc["height"], fc["width"])), "depth": depth})
    rng, rel = T.beams_from_faces(faces, s)
    assert rng.shape == (360,) and rel.all()
    for b in (0, 90, 180, 270):
        assert abs(rng[b] - 5.0) < 0.01
    assert abs(rng[30] - 5.0 / math.cos(math.radians(29.5))) < 0.03
    assert rng[45] == T.W.MAX_RANGE and rng[135] == T.W.MAX_RANGE
    # a face with low alpha: its beams are unreliable
    faces[1]["alpha"][:] = 0.3
    rng2, rel2 = T.beams_from_faces(faces, s)
    assert not rel2[60:121].any() and rel2[:44].all() and rel2[136:].all()


def test_twin_scan_through_frame_and_renderer():
    fr = _frame()
    x0, y0 = 40.0, -20.0
    rend = room_renderer(fr, walls_x=(x0 - 4.0, x0 + 5.0), walls_y=(y0 - 7.0, y0 + 3.0), hole_deg=(200.0, 220.0))
    rng, rel = T.twin_scan(None, fr, (x0, y0), T.CAM_H, render_fn=rend)
    assert abs(rng[0] - 5.0) < 0.01 and abs(rng[90] - 3.0) < 0.01 and abs(rng[180] - 4.0) < 0.01
    assert rng[270] == T.W.MAX_RANGE                      # the south wall is 7 m away
    assert not rel[202:219].any() and rel[:199].all() and rel[222:].all()
    m = T.masked_ranges(rng, rel)
    assert np.isnan(m[210]) and m[0] == rng[0]


def test_unreliable_beams_never_free_cells():
    """Review Focus: cells seen only along low-alpha beams never become free (online map and reference map)."""
    outline = np.array([[0.0, 0.0], [12.0, 0.0], [12.0, 12.0], [0.0, 12.0]])
    tmpl = W.grid_of([], outline)
    xy = np.array([6.05, 6.05])
    rng = np.full(360, 4.0)
    rel = np.ones(360, bool)
    rel[80:101] = False                                     # north sector unreliable
    om = W.OnlineMap(tmpl)
    om.update(xy, T.masked_ranges(rng, rel))
    north = tmpl.world_to_cell(np.array([6.05, 8.55]))
    east = tmpl.world_to_cell(np.array([8.55, 6.05]))
    assert om.state[tuple(north)] == W.UNKNOWN
    assert om.state[tuple(east)] == W.FREE
    ref, state = T.reference_from_scans(tmpl, tmpl.occ, [xy], [(rng, rel)])
    assert ref.occ[tuple(north)] and not ref.plan_free[tuple(north)]
    assert not ref.occ[tuple(east)]
    hit = tmpl.world_to_cell(np.array([10.05, 6.05]))
    # R11: one beam ends there and none passes: unknown, so the reference keeps it occupied
    assert state[tuple(hit)] == W.UNKNOWN and ref.occ[tuple(hit)]


# ------------------------------------------------------------------------------------------------ storey and maps
def test_walk_poses_every_metre():
    xy = np.c_[np.linspace(0, 10, 101), np.zeros(101)]
    out = T.walk_poses(xy)
    assert np.allclose(out[0], [0, 0]) and len(out) == 11
    assert (np.hypot(*np.diff(out, axis=0).T) >= 1.0 - 1e-9).all()


def test_choose_start_skips_poses_without_free_cell():
    outline = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    tmpl = W.grid_of([], outline)
    occ = tmpl.occ.copy()
    occ[:, :40] = True                                      # x < 3.5 m (incl. pad) blocked
    ref = W.grid_from_mask(tmpl, occ)
    walk = np.array([[1.0, 5.0], [6.0, 5.0]])
    st, k = T.choose_start(ref, walk)
    assert k == 1 and np.allclose(st, [6.0, 5.0])
    walk2 = np.array([[3.6, 5.0]])
    st2, k2 = T.choose_start(ref, walk2)
    assert k2 == 0 and ref.plan_free[tuple(ref.world_to_cell(st2))] and np.hypot(*(st2 - walk2[0])) <= 1.0
    assert T.choose_start(ref, np.array([[1.0, 5.0]])) == (None, None)


def test_twin_storey_from_registration():
    import realtest_loc as RL
    reg, _ = T.load_registration(T.CLIP, T.PLAN, T.TAG)
    _, _, els = RL.load_view(T.CLIP, T.PLAN, T.TAG)
    st, walk = T.twin_storey(reg, els)
    assert len(st.columns) == 45 and len(st.obstacles) == 20 and len(set(st.column_ids)) == 45
    assert st.level == "twin" and walk.shape[1] == 2 and len(walk) > 50
    # R9: the storey's columns are the BIM footprints dilated by the formwork band; the BIM corners are kept
    assert T.LOS_BAND_M == 0.2 and st.meta["los_band_m"] == T.LOS_BAND_M
    bim = T.bim_columns_of(st)
    cols = [e for e in els if e["class"] == "IfcColumn"]
    for e, poly in zip(cols, st.columns):
        K = np.asarray(e["corners"], float)
        assert np.array_equal(bim[str(e["guid"])], K)
        assert np.allclose(W.column_centre(poly), W.column_centre(K), atol=1e-9)
        assert np.allclose(poly.min(0), K.min(0) - T.LOS_BAND_M) and np.allclose(poly.max(0), K.max(0) + T.LOS_BAND_M)
    from shapely.geometry import Point, Polygon
    P = Polygon(st.outline)
    traj = np.array([[q["x"], q["y"]] for q in reg["trajectory"]])
    inside = np.mean([P.buffer(1e-6).contains(Point(p)) for p in traj[::25]])
    assert inside > 0.95                                    # the largest walked piece holds nearly every frame
    assert (np.hypot(*np.diff(walk, axis=0).T) >= 1.0 - 1e-9).all()


# ------------------------------------------------------------------------------------------------ episode adapter
def test_twin_world_routes_true_grid_scan_and_views():
    outline = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    col = _sq(5.0, 5.0, 0.5)
    st = W.Storey(outline=outline, columns=[col], column_ids=["C"], obstacles=[], start=np.array([2.0, 5.0]),
                  level="twin", seed=0)
    tmpl = W.grid_of([col], outline)
    ref = W.grid_from_mask(tmpl, tmpl.occ)
    rel = np.ones(360, bool)
    rel[:10] = False
    scans, views = [], []

    def scan_fn(xy, n_beams, max_range):
        scans.append(tuple(xy))
        return np.full(n_beams, 3.0), rel

    def view_fn(cid, poly, xy):
        views.append((cid, tuple(xy)))
        return {"ok": True} if xy[0] < 2.5 else None

    fake = types.ModuleType("fake_env")
    fake.scan, fake.valid_view = W.scan, W.valid_view          # as after "from dr_world import scan, valid_view"
    orig_scan, orig_vv = W.scan, W.valid_view
    other = W.grid_of([], outline)
    with T.TwinWorld(st, ref, scan_fn, view_fn, extra_modules=[fake]) as world:
        assert W.true_grid(st) is ref
        r = fake.scan(ref, np.array([2.0, 5.0]))
        assert np.isnan(r[:10]).all() and (r[10:] == 3.0).all()
        assert not np.isnan(W.scan(other, np.array([2.0, 5.0]))).any() and len(scans) == 1
        p = np.array([2.0, 5.0])
        assert W.valid_view(ref, p, col, []) is True and views == [("C", (2.0, 5.0))]
        assert fake.valid_view(ref, p, col, []) is True and len(views) == 1      # cached
        q = np.array([2.6, 5.0])
        assert W.valid_view(ref, q, col, []) is True and len(views) == 1         # not the scanned pose: plan rule
        W.scan(ref, q)
        assert W.valid_view(ref, q, col, []) is False and len(views) == 2        # twin rules refuse it
        assert W.valid_view(ref, np.array([4.5, 5.0]), col, []) is False         # 0.5 m: plan rule refuses
        assert world.calls["scan"] == 2 and world.calls["gated"] == 2
        assert world.gated_views() == [("C", (2.0, 5.0))]
    assert W.scan is orig_scan and W.valid_view is orig_vv and fake.scan is orig_scan
    assert W.true_grid(st) is not ref


# ------------------------------------------------------------------------------------------------ labels
def test_fuse_labels_mean_over_seeds_and_views():
    views = [{"code": "a1", "column": "A"}, {"code": "a2", "column": "A"}, {"code": "b1", "column": "B"},
             {"code": "c1", "column": "C"}, {"code": "d1", "column": "D"}, {"code": "d2", "column": "D"}]
    probs = {0: {"a1": [0.6, 0.4, 0.0], "a2": [0.1, 0.9, 0.0], "b1": [0.2, 0.7, 0.1], "c1": [0.0, 0.0, 1.0],
                 "d1": [0.5, 0.5, 0.0], "d2": [0.5, 0.5, 0.0]},
             1: {"a1": [0.6, 0.4, 0.0], "a2": [0.1, 0.9, 0.0], "b1": [0.4, 0.5, 0.1], "c1": [0.0, 0.2, 0.8],
                 "d1": [0.5, 0.5, 0.0], "d2": [0.5, 0.5, 0.0]}}
    truth = {"A": "kalipta", "B": "dokulmus", "D": "kalipta", "E": "filiz"}
    out = T.fuse_labels(views, probs, truth)
    assert out["columns"]["A"]["fused"] == "kalipta" and out["columns"]["A"]["single"] == "dokulmus"
    assert out["columns"]["B"]["fused"] == "kalipta"
    assert out["columns"]["D"]["fused"] is None                   # tie: no label, counts wrong
    assert out["columns"]["C"]["truth"] is None
    s = out["summary"]
    assert s["columns_with_truth"] == 4 and s["viewed_with_truth"] == 3
    assert s["fused_correct"] == 1 and s["single_correct"] == 0
    assert s["views_with_truth"] == 5 and s["view_correct"] == 1   # only a2; a1 and b1 wrong, d1 and d2 tied
    empty = T.fuse_labels([], {0: {}, 1: {}}, truth)
    assert empty["summary"]["fused_correct"] == 0 and empty["summary"]["fused_accuracy_of_truth"] == 0.0


# ------------------------------------------------------------------------------------------------ run plumbing
def _small_twin(band=0.0):
    fr = _frame()
    outline = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    bims = [_sq(5.0, 5.0, 0.5), _sq(8.0, 2.0, 0.5)]
    cols = [T.formwork_band(b, band) for b in bims] if band else bims
    meta = {"bim_columns": bims, "los_band_m": band} if band else {}
    st = W.Storey(outline=outline, columns=cols, column_ids=["A", "B"], obstacles=[], start=np.array([2.0, 5.0]),
                  level="twin", seed=0, meta=meta)
    tmpl = T.template_of(st)
    ref = W.grid_from_mask(tmpl, tmpl.occ)
    rend = room_renderer(fr, walls_x=(-20.0, 30.0), walls_y=(-20.0, 30.0))
    return fr, st, ref, rend


@pytest.mark.parametrize("band", [0.0, 0.2])
def test_run_twin_writes_counted_views_and_crops(tmp_path, band):
    fr, st, ref, rend = _small_twin(band)

    def runner(storey):                                     # what an Episode does: scan, then add valid views
        true = W.true_grid(storey)
        assert true is ref
        views = {c: [] for c in storey.column_ids}
        path = []
        for p in ([2.0, 5.0], [2.0, 7.5], [5.0, 8.0]):
            p = np.array(p)
            r = W.scan(true, p)
            assert not np.isnan(r).any() and (r == W.MAX_RANGE).all()
            path.append(p)
            for c, poly in zip(storey.column_ids, storey.columns):
                if W.valid_view(true, p, poly, views[c]):
                    views[c].append(p)
        views["B"].append(np.array([5.0, 2.0]))             # a view the gate never saw: rendered after the episode
        return {"columns_total": 2, "refused": 0, "path_m": 5.5, "views": views, "path": path}

    out = str(tmp_path / "run1")
    doc = T.run_twin(st, ref, fr, _pinhole(), None, runner, out, render_fn=rend, header={"policy": "fake"})
    assert doc["twin"]["views_counted"] == 4 and doc["twin"]["columns_viewed"] == 2
    assert doc["twin"]["views_from"] == "result" and doc["twin"]["calls"]["gated"] >= 3
    vs = doc["views"]
    assert [v["column"] for v in vs] == ["A", "A", "A", "B"] and all(v["counted"] for v in vs)
    assert [v["gated_in_episode"] for v in vs] == [True, True, True, False]
    assert [v["code"] for v in vs] == ["V0001", "V0002", "V0003", "V0004"]
    for v in vs:
        with open(v["crop"], "rb") as fh:
            assert fh.read(2) == b"\xff\xd8"
    # R9: box, window and d_col come from the BIM corners, gated and post-checked views alike
    bim, cam = T.bim_columns_of(st), _pinhole()
    for v, poly in zip(vs, [st.columns[0]] * 3 + [st.columns[1]]):
        assert v["d_col"] == T.view_geometry(cam, bim[v["column"]], v["xy"])["d_col"]
        if band:
            assert abs(T.view_geometry(cam, poly, v["xy"])["d_col"] - v["d_col"]) > 0.1
    saved = json.load(open(os.path.join(out, "run.json"), encoding="utf-8"))
    assert saved["policy"] == "fake" and saved["metrics"]["path_m"] == 5.5 and "jpeg" not in json.dumps(saved)
    with pytest.raises(FileExistsError):
        T.run_twin(st, ref, fr, _pinhole(), None, runner, out, render_fn=rend)
    assert W.true_grid(st) is not ref


def test_run_twin_stops_when_the_episode_bypasses_the_twin(tmp_path):
    fr, st, ref, rend = _small_twin()
    with pytest.raises(RuntimeError):
        T.run_twin(st, ref, fr, _pinhole(), None, lambda s: {"views": {}}, str(tmp_path / "run2"), render_fn=rend)
    assert not os.path.exists(tmp_path / "run2")


def test_face_camera_covers_the_band():
    fc = T.face_camera()
    assert fc["width"] == T.FACE_W and fc["fx"] == fc["fy"] == T.FACE_W / 2
    assert math.degrees(math.atan(fc["cy"] / fc["fy"])) >= T.BAND_DEG
    assert math.degrees(math.atan((fc["height"] - fc["cy"]) / fc["fy"])) >= T.BAND_DEG


def test_views_of_result_formats():
    _, st, _, _ = _small_twin()
    d = T.views_of_result({"views": {"B": [np.array([5.0, 2.0])], "A": [(2.0, 5.0), (2.0, 7.5)]}}, st)
    assert d == [("A", (2.0, 5.0)), ("A", (2.0, 7.5)), ("B", (5.0, 2.0))]
    lst = T.views_of_result({"view_poses": [{"column": "B", "xy": [5.0, 2.0]}]}, st)
    assert lst == [("B", (5.0, 2.0))]
    assert T.views_of_result({}, st) is None
    assert T.views_of_result({"views": [(1, 2)]}, st) is None           # unknown format: the gate record is used
    assert T.views_of_result({"views": {"Z": [(1.0, 2.0)]}}, st) is None


# ------------------------------------------------------------------------------------------------ fix round: R9, R10
def _formwork_world(surface_m, band=True, prop_at=None):
    """A 0.5 m BIM column whose twin surface (formwork) lies surface_m outside its footprint. The reference map comes
    from reference_from_scans over exact scans of that surface (all beams reliable) at walk poses on two rings."""
    outline = np.array([[0.0, 0.0], [12.0, 0.0], [12.0, 12.0], [0.0, 12.0]])
    cen = np.array([6.03, 5.97])
    bim = _sq(cen[0], cen[1], 0.5)
    col = T.formwork_band(bim) if band else bim
    meta = {"bim_columns": [bim], "los_band_m": T.LOS_BAND_M} if band else {}
    st = W.Storey(outline=outline, columns=[col], column_ids=["C"], obstacles=[], start=cen + [0.0, -3.0],
                  level="twin", seed=0, meta=meta)
    surf = [_sq(cen[0], cen[1], 0.5 + 2 * surface_m)]
    if prop_at is not None:
        surf.append(W.prop_polygon(prop_at))
    truth = W.grid_of(surf, outline)
    ang = np.radians(np.arange(0, 360, 15) - 90.0)
    walk = np.concatenate([cen + r * np.c_[np.cos(ang), np.sin(ang)] for r in (3.0, 2.0)])
    scans = [(W.scan(truth, p), np.ones(W.N_BEAMS, bool)) for p in walk]
    tmpl = T.template_of(st)
    ref, _ = T.reference_from_scans(tmpl, tmpl.occ, walk, scans)
    return st, bim, ref, cen, truth, walk


@pytest.mark.parametrize("surface_m", [0.10, 0.15])
def test_formwork_band_keeps_line_of_sight_to_a_column_in_formwork(surface_m):
    """R9: the twin surface of a column in formwork lies outside the BIM footprint; with the 0.2 m band the column's
    own cells start at that surface, so views from the open side count. The BIM footprint alone refuses them all."""
    import dr_env as E
    st, bim, ref, cen, _, _ = _formwork_world(surface_m)
    col = st.columns[0]
    assert np.allclose(W.column_centre(col), W.column_centre(bim), atol=1e-9)
    ang = np.radians(np.arange(0, 360, 30))
    vps = np.concatenate([cen + r * np.c_[np.cos(ang), np.sin(ang)] for r in (1.5, 2.5)])
    assert all(W.line_of_sight(ref, p, col) for p in vps)
    assert all(W.valid_view(ref, p, col, []) for p in vps)
    assert len(E.view_candidates(ref, st)["C"]["xy"]) > 500
    st0, _, ref0, _, _, _ = _formwork_world(surface_m, band=False)
    assert not any(W.line_of_sight(ref0, p, bim) for p in vps)
    assert len(E.view_candidates(ref0, st0)["C"]["xy"]) == 0


def test_formwork_band_still_blocked_by_an_occluder():
    """R9: a prop 1.2 m in front of the column still blocks the line of sight; the open side stays clear."""
    cen = np.array([6.03, 5.97])
    st, _, ref, _, _, _ = _formwork_world(0.10, prop_at=cen + [1.2, 0.0])
    col = st.columns[0]
    assert not W.line_of_sight(ref, cen + [2.5, 0.0], col)
    assert not W.valid_view(ref, cen + [2.5, 0.0], col, [])
    assert W.line_of_sight(ref, cen + [0.0, 2.5], col) and W.line_of_sight(ref, cen + [-2.5, 0.0], col)


def test_twin_world_gives_the_bim_corners_to_the_gate():
    _, st, ref, _ = _small_twin(0.2)
    seen = []

    def view_fn(cid, poly, xy):
        seen.append((cid, np.asarray(poly, float)))
        return {"ok": True}

    with T.TwinWorld(st, ref, lambda xy, n, mr: (np.full(n, mr), np.ones(n, bool)), view_fn):
        W.scan(ref, np.array([2.0, 5.0]))
        assert W.valid_view(ref, np.array([2.0, 5.0]), st.columns[0], []) is True
    assert seen[0][0] == "A" and np.array_equal(seen[0][1], _sq(5.0, 5.0, 0.5))


def _gate_world(side=10.0):
    outline = np.array([[0.0, 0.0], [side, 0.0], [side, side], [0.0, side]])
    col = _sq(side / 2, side / 2, 0.5)
    start = np.array([side / 2 - 3.0 if side >= 8 else 1.0, side / 2])
    st = W.Storey(outline=outline, columns=[col], column_ids=["C"], obstacles=[], start=start, level="twin", seed=0)
    tmpl = T.template_of(st)
    ref = W.grid_from_mask(tmpl, tmpl.occ)
    orig_scan = W.scan

    def scan_fn(xy, n_beams, max_range):
        return orig_scan(ref, xy, n_beams, max_range), np.ones(n_beams, bool)
    return st, ref, scan_fn, start


def test_twin_world_drops_refused_candidates_so_a_greedy_loop_ends():
    """R10: the twin refuses the poses near the start (stub gate). A greedy loop that always flies to the nearest
    candidate would stay at the start with zero moves for ever; with the refused poses dropped it moves on, never
    picks a target twice and gets its view. ep.open follows the pruned candidates; all is restored on exit."""
    import dr_env as E
    st, ref, scan_fn, start = _gate_world()
    n0 = len(E.view_candidates(ref, st)["C"]["xy"])
    init0 = E.Episode.__init__

    def view_fn(cid, poly, xy):
        return None if np.hypot(*(np.asarray(xy) - start)) <= 0.3 else {"ok": True}

    with T.TwinWorld(st, ref, scan_fn, view_fn) as world:
        ep = E.Episode(st, 200)
        c = ep.cands["C"]
        assert c is E.view_candidates(ref, st)["C"]
        assert ep.views["C"] == [] and world.calls["gate_refused"] == 1 and world.calls["candidates_pruned"] > 0
        assert np.hypot(*(c["xy"] - ep.start).T).min() > T.PRUNE_M
        targets = []
        for _ in range(12):
            if ep.views["C"]:
                break
            t = c["xy"][int(np.argmin(np.hypot(*(c["xy"] - ep.pos).T)))].copy()
            assert not any(np.allclose(t, s) for s in targets)
            targets.append(t)
            E.go_to(ep, t, grid_fn=lambda: ep.true)
        assert len(ep.views["C"]) == 1 and np.hypot(*(ep.views["C"][0] - start)) > 0.3
        for p in world.refused["C"]:
            assert (np.hypot(*(c["xy"] - p).T) > T.PRUNE_M).all()
        assert ep.open["C"] == ep._further("C")
        assert len(c["xy"]) < n0
    assert len(E.view_candidates(ref, st)["C"]["xy"]) == n0 and E.Episode.__init__ is init0


def test_twin_world_refusing_every_candidate_ends_the_episode():
    """R10: when the twin refuses every candidate of the only column, the column is no longer open and the next pose
    ends the episode with the +2 (no further valid view is reachable)."""
    import dr_env as E
    st, ref, scan_fn, start = _gate_world(6.0)
    with T.TwinWorld(st, ref, scan_fn, lambda cid, poly, xy: None) as world:
        ep = E.Episode(st, 50)
        c = ep.cands["C"]
        assert not ep.done and ep.open["C"] is True and len(c["xy"]) > 0
        for _ in range(3000):
            if len(c["xy"]) == 0:
                break
            p = c["xy"][0].copy()
            W.scan(ref, p)                                  # the drone's pose
            assert W.valid_view(ref, p, st.columns[0], []) is False
        assert len(c["xy"]) == 0 and ep.open["C"] is False and not ep.done
        parts = ep.step_move(0)
        assert parts["moved"] and ep.done and ep.end_reason == "complete" and parts["terminal"] == E.R_TERMINAL
        assert ep.metrics()["columns_viewed"] == 0 and world.calls["gate_refused"] > 1


def _three_columns(blocked=True, block_x=10.0):
    """Columns A (open), B and C; with blocked the reference is occupied beyond x = block_x m (never seen)."""
    outline = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 6.0], [0.0, 6.0]])
    bims = [_sq(3.0, 3.0, 0.5), _sq(14.0, 3.0, 0.5), _sq(17.0, 3.0, 0.5)]
    st = W.Storey(outline=outline, columns=[T.formwork_band(b) for b in bims], column_ids=["A", "B", "C"],
                  obstacles=[], start=np.array([1.0, 3.0]), level="twin", seed=0,
                  meta={"bim_columns": bims, "los_band_m": T.LOS_BAND_M})
    tmpl = T.template_of(st)
    occ = tmpl.occ.copy()
    if blocked:
        occ[:, int(tmpl.world_to_cell(np.array([block_x, 3.0]))[1]):] = True
    return st, tmpl, W.grid_from_mask(tmpl, occ)


def test_candidate_check_and_hits_near_columns():
    st, tmpl, ref = _three_columns()
    chk = T.candidate_check(ref, st)
    assert chk["counts"]["A"] > 0 and chk["counts"]["B"] == 0 and chk["counts"]["C"] == 0
    assert chk["total"] == 3 and chk["no_candidate"] == 2 and chk["ok"] is False
    st1, _, ref1 = _three_columns(blocked=False)
    chk1 = T.candidate_check(ref1, st1)
    assert chk1["no_candidate"] == 0 and chk1["ok"] is True
    st2, _, ref2 = _three_columns(block_x=15.5)            # only C lacks candidates: not most columns
    chk2 = T.candidate_check(ref2, st2)
    assert chk2["counts"]["B"] > 0 and chk2["counts"]["C"] == 0 and chk2["no_candidate"] == 1 and chk2["ok"] is True
    hits = np.zeros(tmpl.shape, bool)
    for y in (2.83, 2.93, 3.03, 3.13):                    # cells centred 0.20 m east of A's BIM face
        hits[tuple(tmpl.world_to_cell(np.array([3.43, y])))] = True
    hits[tuple(tmpl.world_to_cell(np.array([3.63, 3.03])))] = True      # 0.40 m from the BIM face: not near
    hits[tuple(tmpl.world_to_cell(np.array([3.93, 3.03])))] = True      # 0.70 m away: not near
    hits[tuple(tmpl.world_to_cell(np.array([17.03, 3.03])))] = True     # inside C's footprint
    assert T.hits_near_columns(tmpl, hits, st) == {"A": 4, "B": 0, "C": 1}


class _PastGuard(Exception):
    pass


@pytest.mark.parametrize("blocked", [True, False])
def test_cmd_run_stops_when_most_columns_have_no_candidate(tmp_path, monkeypatch, blocked):
    st, _, ref = _three_columns(blocked)
    walk = np.array([[1.0, 3.0], [2.0, 3.0]])
    monkeypatch.setattr(T, "OUT", str(tmp_path))
    monkeypatch.setattr(T, "load_context", lambda: {"storey": st, "walk": walk, "frame": None, "cam": None,
                                                    "inputs": {}})
    monkeypatch.setattr(T, "load_reference", lambda storey: (ref, {"twin_ply_sha16": "x", "npz_sha16": "y"}))

    def past(*a, **k):
        raise _PastGuard()
    monkeypatch.setattr(T, "policy_runner", past)
    monkeypatch.setattr(T, "load_twin", past)
    if blocked:
        with pytest.raises(SystemExit, match="no candidate"):
            T.cmd_run("greedy", None, "r1", "cpu")
    else:
        with pytest.raises(_PastGuard):
            T.cmd_run("greedy", None, "r1", "cpu")
    assert not os.path.exists(tmp_path / "r1")


def test_cmd_reference_writes_column_candidates_and_hits(tmp_path, monkeypatch, capsys):
    cen = np.array([6.03, 5.97])
    a = math.radians(-82.5)                                 # 0.13 m outside the walk between the first two poses
    st, _, _, cen, truth, walk = _formwork_world(0.10, prop_at=cen + 3.1 * np.array([math.cos(a), math.sin(a)]))
    ply = tmp_path / "twin.ply"
    ply.write_bytes(b"not a twin")
    ctx = {"storey": st, "walk": walk, "frame": None, "cam": None, "inputs": {}}
    monkeypatch.setattr(T, "REF_DIR", str(tmp_path / "reference"))
    monkeypatch.setattr(T, "TWIN_PLY", str(ply))
    monkeypatch.setattr(T, "load_context", lambda: ctx)
    monkeypatch.setattr(T, "load_twin", lambda device: None)
    monkeypatch.setattr(T, "twin_scan", lambda scene, frame, xy, h: (W.scan(truth, xy), np.ones(W.N_BEAMS, bool)))
    monkeypatch.setattr(T, "log_line", lambda text: None)
    T.cmd_reference("cpu")
    doc = json.load(open(tmp_path / "reference" / "reference.json", encoding="utf-8"))
    assert doc["los_band_m"] == T.LOS_BAND_M and doc["start_walk_index"] == 0
    assert doc["columns"]["C"]["candidates"] > 500 and doc["columns"]["C"]["hit_cells_near"] > 0
    assert doc["columns_no_candidate"] == 0 and doc["columns_with_hits_near"] == 1
    # R11: counts saved with the old keys; the occupancy follows the counting rule and the walk corridor
    assert doc["format"] == T.REF_FORMAT and doc["corridor_m"] == T.CORRIDOR_M and doc["hit_min"] == T.HIT_MIN
    z = np.load(tmp_path / "reference" / "reference.npz")
    assert set(z.files) >= {"occ", "state", "origin", "shape", "res", "walk", "ranges", "reliable", "h", "m"}
    tmpl = T.template_of(st)
    scans = [(z["ranges"][k], z["reliable"][k]) for k in range(len(walk))]
    h, m = T.scan_counts(tmpl, walk, scans)
    assert np.array_equal(z["h"], h) and np.array_equal(z["m"], m)
    want = T.count_state(h, m, tmpl.occ, T.walk_corridor(tmpl, walk))
    assert np.array_equal(z["state"], want) and np.array_equal(z["occ"], want != W.FREE)
    prop = truth.occ & ~tmpl.occ & T.walk_corridor(tmpl, walk)
    assert prop.any() and (T.count_state(h, m, tmpl.occ)[prop] == W.OCC).all()   # the counts: occupied
    assert (z["state"][prop] == W.FREE).all()                                    # the corridor frees it
    assert doc["walk_pose_cells"] == len(walk) and doc["walk_pose_cells_plan_free"] == len(walk)
    with pytest.raises(SystemExit):
        T.cmd_reference("cpu")


# ------------------------------------------------------------------------------------------------ fix round 2: R11
def _room12():
    return W.grid_of([], np.array([[0.0, 0.0], [12.0, 0.0], [12.0, 12.0], [0.0, 12.0]]))


def _one_beam(r, beam=0):
    """A scan whose only reliable beam is `beam` (k degrees) with range r."""
    rng = np.full(W.N_BEAMS, W.MAX_RANGE)
    rel = np.zeros(W.N_BEAMS, bool)
    rng[beam], rel[beam] = r, True
    return rng, rel


def _cell(tmpl, x, y):
    return tuple(int(v) for v in tmpl.world_to_cell(np.array([x, y])))


def _sticky_reference(tmpl, poses, scans):
    """The first reference rule (R5): dr_world.OnlineMap, a hit cell stays occupied."""
    om = W.OnlineMap(tmpl, prior_occ=tmpl.occ)
    for p, (rng, rel) in zip(poses, scans):
        om.update(np.asarray(p, float), T.masked_ranges(rng, rel))
    return W.grid_from_mask(tmpl, om.state != W.FREE), om.state


def test_single_hit_passed_by_five_beams_ends_free():
    """R11: a cell where one beam ends and five other beams pass through is free (the sticky rule kept it)."""
    tmpl = _room12()
    X = _cell(tmpl, 8.05, 6.05)
    poses = [np.array([6.05, 6.05])] + [np.array([x, 6.05]) for x in (2.55, 3.05, 4.05, 5.05, 6.05)]
    scans = [_one_beam(2.0)] + [_one_beam(W.MAX_RANGE)] * 5
    h, m = T.scan_counts(tmpl, poses, scans)
    assert h[X] == 1 and m[X] == 5
    ref, state = T.reference_from_scans(tmpl, tmpl.occ, poses, scans)
    assert state[X] == W.FREE and not ref.occ[X]
    assert _sticky_reference(tmpl, poses, scans)[1][X] == W.OCC


def test_cell_hit_by_four_scans_and_passed_once_ends_occupied():
    """R11: h >= 2 and h >= m is occupied (also at h == m); h = 2 < m = 3 is free; one hit and no pass is unknown
    (occupied in the reference); prior cells stay occupied."""
    tmpl = _room12()
    rows = {"four_one": 6.05, "two_two": 3.05, "two_three": 1.05, "one_zero": 9.05}
    hits = {"four_one": (4.05, 5.05, 6.05, 7.05), "two_two": (8.05, 9.05), "two_three": (8.05, 9.05),
            "one_zero": (8.05,)}
    target = {"four_one": 8.05, "two_two": 10.05, "two_three": 10.05, "one_zero": 10.05}
    passes = {"four_one": (2.55,), "two_two": (4.55, 5.05), "two_three": (4.25, 4.55, 5.05), "one_zero": ()}
    poses, scans = [], []
    for k, y in rows.items():
        for x in hits[k]:
            poses.append(np.array([x, y]))
            scans.append(_one_beam(target[k] - x))
        for x in passes[k]:
            poses.append(np.array([x, y]))
            scans.append(_one_beam(W.MAX_RANGE))
    h, m = T.scan_counts(tmpl, poses, scans)
    ref, state = T.reference_from_scans(tmpl, tmpl.occ, poses, scans)
    want = {"four_one": (4, 1, W.OCC), "two_two": (2, 2, W.OCC), "two_three": (2, 3, W.FREE),
            "one_zero": (1, 0, W.UNKNOWN)}
    for k, (hk, mk, sk) in want.items():
        X = _cell(tmpl, target[k], rows[k])
        assert (h[X], m[X], state[X]) == (hk, mk, sk), k
        assert ref.occ[X] == (sk != W.FREE)
    assert (state[tmpl.occ] == W.OCC).all() and ref.occ[tmpl.occ].all()


def test_scan_counts_follow_the_online_map_traversal():
    """h > 0 exactly where dr_world.OnlineMap (no prior) has a hit, m > 0 and h == 0 exactly where it has free; NaN
    (unreliable) beams count nothing."""
    outline = np.array([[0.0, 0.0], [12.0, 0.0], [12.0, 12.0], [0.0, 12.0]])
    truth = W.grid_of([_sq(4.0, 4.0, 1.0), _sq(8.3, 7.1, 0.6), W.prop_polygon([6.2, 9.0])], outline)
    tmpl = W.grid_of([], outline)
    rs = np.random.default_rng(3)
    poses = [np.array(p) for p in ([2.03, 2.11], [6.4, 5.2], [9.7, 3.3], [5.5, 10.6], [10.2, 10.1])]
    scans = []
    for p in poses:
        rel = rs.random(W.N_BEAMS) > 0.2
        scans.append((W.scan(truth, p), rel))
    om = W.OnlineMap(tmpl)
    for p, (rng, rel) in zip(poses, scans):
        om.update(p, T.masked_ranges(rng, rel))
    h, m = T.scan_counts(tmpl, poses, scans)
    assert np.array_equal(h > 0, om.state == W.OCC)
    assert np.array_equal((m > 0) & (h == 0), om.state == W.FREE)
    h0, m0 = T.scan_counts(tmpl, poses[:1], [(scans[0][0], np.zeros(W.N_BEAMS, bool))])
    assert not h0.any() and not m0.any()


def test_walk_corridor_frees_cells_near_the_walk():
    """R11: cells whose centre lies within 0.30 m of the walk polyline are free even when floater beams ended there
    (one beam: unknown by the counts; two beams and no pass: occupied by the counts); BIM prior cells stay occupied;
    a registration gap (> 2.0 m between walk poses) is not bridged; a lone pose gets a disc."""
    outline = np.array([[0.0, 0.0], [12.0, 0.0], [12.0, 12.0], [0.0, 12.0]])
    col = np.array([[5.85, 6.35], [6.25, 6.35], [6.25, 6.75], [5.85, 6.75]])      # BIM column 0.3 m north of the walk
    tmpl = W.grid_of([col], outline)
    walk = np.array([[2.05, 6.05], [4.05, 6.05], [6.05, 6.05], [8.05, 6.05], [8.05, 10.05]])
    cor = T.walk_corridor(tmpl, walk)
    assert cor[_cell(tmpl, 5.05, 6.25)] and cor[_cell(tmpl, 5.05, 5.75)] and cor[_cell(tmpl, 3.05, 6.35)]
    assert not cor[_cell(tmpl, 5.05, 6.45)] and not cor[_cell(tmpl, 1.65, 6.05)]
    assert not cor[_cell(tmpl, 8.05, 8.05)]                  # 4 m gap: not walked
    assert cor[_cell(tmpl, 8.05, 10.25)] and not cor[_cell(tmpl, 8.05, 10.45)]
    one, two = _cell(tmpl, 4.05, 6.25), _cell(tmpl, 6.05, 5.85)
    rng2, rel2 = _one_beam(0.2, 270)
    rng2[269], rel2[269] = 0.2, True                         # two beams end in the same cell, none passes
    scans = [_one_beam(W.MAX_RANGE, 180), _one_beam(0.2, 90), (rng2, rel2), _one_beam(W.MAX_RANGE),
             _one_beam(W.MAX_RANGE, 90)]
    h, m = T.scan_counts(tmpl, walk, scans)
    assert (h[one], m[one]) == (1, 0) and (h[two], m[two]) == (2, 0)
    ref0, st0 = T.reference_from_scans(tmpl, tmpl.occ, walk, scans)
    assert st0[one] == W.UNKNOWN and st0[two] == W.OCC and ref0.occ[one] and ref0.occ[two]
    ref, st = T.reference_from_scans(tmpl, tmpl.occ, walk, scans, walk=walk)
    assert st[one] == W.FREE and st[two] == W.FREE and not ref.occ[one] and not ref.occ[two]
    prior_in = cor & tmpl.occ
    assert prior_in.any() and (st[prior_in] == W.OCC).all() and ref.occ[prior_in].all()
    assert st[_cell(tmpl, 5.05, 6.45)] == W.UNKNOWN and ref.occ[_cell(tmpl, 5.05, 6.45)]


def test_corridor_reference_has_plan_free_cells_and_a_start():
    """R11: a corridor 1.2 m wide between twin walls, walked along its middle, with four floater beams per scan near
    the walk. The sticky rule leaves no plan-free cell and no start; the counting rule with the walk corridor gives a
    plannable corridor, every walk pose plan-free, and a start at the first pose."""
    outline = np.array([[0.0, 0.0], [12.0, 0.0], [12.0, 6.0], [0.0, 6.0]])
    walls = [np.array([[0.0, 2.05], [12.0, 2.05], [12.0, 2.45], [0.0, 2.45]]),
             np.array([[0.0, 3.65], [12.0, 3.65], [12.0, 4.05], [0.0, 4.05]])]
    truth = W.grid_of(walls, outline)
    tmpl = W.grid_of([], outline)
    walk = np.array([[0.55 + k, 3.05] for k in range(12)])
    scans = []
    for p in walk:
        rng = W.scan(truth, p)
        rng[[0, 90, 180, 270]] = 0.27                       # floaters 0.27 m ahead, behind and to the sides
        scans.append((rng, np.ones(W.N_BEAMS, bool)))
    old, _ = _sticky_reference(tmpl, walk, scans)
    assert old.plan_free.sum() == 0 and T.choose_start(old, walk) == (None, None)
    ref, state = T.reference_from_scans(tmpl, tmpl.occ, walk, scans, walk=walk)
    assert ref.plan_free.sum() > 0
    assert all(ref.plan_free[_cell(tmpl, *p)] for p in walk)
    for p in walk:
        for dx, dy in ((0.27, 0.0), (-0.27, 0.0), (0.0, 0.27), (0.0, -0.27)):
            assert state[_cell(tmpl, p[0] + dx, p[1] + dy)] == W.FREE
    assert state[_cell(tmpl, 5.05, 2.45)] == W.OCC and state[_cell(tmpl, 5.05, 3.65)] == W.OCC
    assert ref.occ[_cell(tmpl, 5.05, 1.55)]                 # behind a wall: never seen
    start, k = T.choose_start(ref, walk)
    assert k == 0 and start is not None and ref.plan_free[_cell(tmpl, *start)]


def test_counting_map_frees_a_cell_and_refreshes_its_grid():
    """R11: the twin-run online map moves a cell from occupied (two hits) to free (three passes) and its grid cache
    follows; prior cells stay occupied; NaN beams count nothing."""
    tmpl = _room12()
    om = T.CountingMap(tmpl, prior_occ=tmpl.occ)
    assert isinstance(om, W.OnlineMap) and (om.state[tmpl.occ] == W.OCC).all()
    X = _cell(tmpl, 8.05, 6.05)
    for x in (6.05, 7.05):
        om.update(np.array([x, 6.05]), T.masked_ranges(*_one_beam(8.05 - x)))
    g1 = om.grid()
    assert om.state[X] == W.OCC and g1.occ[X] and not g1.plan_free[X]
    om.update(np.array([3.05, 6.05]), np.full(W.N_BEAMS, np.nan))
    assert om.grid() is g1
    for x in (2.55, 3.05, 4.05):
        om.update(np.array([x, 6.05]), T.masked_ranges(*_one_beam(W.MAX_RANGE)))
    g2 = om.grid()
    assert (om.h[X], om.m[X]) == (2, 3) and om.state[X] == W.FREE
    assert g2 is not g1 and not g2.occ[X] and g2.plan_free[X]
    assert (om.state[tmpl.occ] == W.OCC).all()


def test_twin_run_counting_map_plans_through_a_single_hit_floater():
    """R11: inside TwinWorld the Episode's online map on the reference is a CountingMap. A floater that one beam of
    the start scan hits does not block planning: go_to flies straight through its cell. The sticky dr_world.OnlineMap
    would mark it occupied and unplannable. Names are restored on exit."""
    import dr_env as E
    outline = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    col = _sq(9.0, 9.0, 0.5)
    start, goal = np.array([2.05, 5.05]), np.array([8.05, 5.05])
    st = W.Storey(outline=outline, columns=[col], column_ids=["C"], obstacles=[], start=start.copy(),
                  level="twin", seed=0)
    tmpl = T.template_of(st)
    ref = W.grid_from_mask(tmpl, tmpl.occ)
    X = _cell(tmpl, 3.55, 5.05)
    orig_scan, orig_map = W.scan, W.OnlineMap

    def scan_fn(xy, n_beams, max_range):
        r = orig_scan(ref, xy, n_beams, max_range)
        if np.allclose(xy, start):
            r = r.copy()
            r[0] = 1.5                                      # one beam ends in X: a floater
        return r, np.ones(n_beams, bool)

    with T.TwinWorld(st, ref, scan_fn, lambda cid, poly, xy: None) as world:
        ep = E.Episode(st, 200)
        assert np.allclose(ep.start, start) and isinstance(ep.online, T.CountingMap)
        assert ep.online.h[X] == 1 and ep.online.state[X] != W.OCC and ep.online.grid().plan_free[X]
        other = W.OnlineMap(W.grid_of([], outline))
        assert type(other) is orig_map                      # a map on another grid keeps the plan rule
        out = E.go_to(ep, goal)
        assert out["status"] == "reached" and out["refused"] == 0
        assert X in {_cell(tmpl, *p) for p in ep.trail}
        assert ep.online.state[X] == W.FREE and world.calls["counting_maps"] == 1
    assert W.OnlineMap is orig_map and W.scan is orig_scan
    om = W.OnlineMap(ref, prior_occ=W.bim_prior(st))
    om.update(start, T.masked_ranges(*scan_fn(start, W.N_BEAMS, W.MAX_RANGE)))
    assert om.state[X] == W.OCC and not om.grid().plan_free[X]


def test_load_reference_refuses_the_first_format(tmp_path, monkeypatch):
    """R11: a reference written under the sticky rule (format drone-twin-reference/1) is not used by run."""
    _, st, ref, _ = _small_twin()
    d = tmp_path / "ref"
    d.mkdir()
    tmpl = T.template_of(st)
    np.savez_compressed(d / "reference.npz", occ=ref.occ, origin=tmpl.origin, shape=np.array(tmpl.shape))
    monkeypatch.setattr(T, "REF_DIR", str(d))
    (d / "reference.json").write_bytes(json.dumps({"format": "drone-twin-reference/1"}).encode())
    with pytest.raises(SystemExit, match="format"):
        T.load_reference(st)
    (d / "reference.json").write_bytes(json.dumps({"format": T.REF_FORMAT}).encode())
    g, meta = T.load_reference(st)
    assert np.array_equal(g.occ, ref.occ) and meta["format"] == T.REF_FORMAT
