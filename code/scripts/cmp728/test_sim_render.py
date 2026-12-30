"""test_sim_render.py -- tests of scripts/cmp728/sim_render.py (protocol D7 simulator). Plain asserts; no pytest.

Run (CPU only, from the project root):  python -B scripts/cmp728/test_sim_render.py
Exits 0 when every test passes, 1 otherwise.

No real image, crop or video is read. The only files written are scratch outputs under work/out/cmp728/dev/:
the contact sheets sim_samples_<arm>.jpg (24 crops each: 8 per stage, the same poses in every arm) with a JSON
sidecar sim_samples_<arm>.json, and sim_render_test_report.json with the measured numbers.

Tests
 1. brute force: an independent face-by-face ray / prism intersection in plain numpy (front faces only, edge and
    z bounds checked directly, every prism against every pixel, no culling) plus matplotlib point-in-polygon for the
    floor and ceiling, at 72 x 96 output for 20 random clutter-arm scenes (stage parts, clutter, beams, random pitch
    and roll); render_crop's instance map must agree on >= 99.9 % of the pixels; the solo mask and the visible
    pixel count are recomputed the same way and must agree within 0.5 % of the solo pixels.
 2. vis_frac on constructed scenes: unoccluded target = 1.0; a wall covering half of the target ~0.5 (element and
    clutter occluder ids); starter bars seen through = 1.0; an occluder behind the target = 1.0; element plus
    clutter = 'both'; the foreground band counts as clutter.
 3. the window equals croprule.window_of(silhouette_points(...)) computed independently from croprule's own element
    table; render_crop reports that window and the target's solo mask is centred horizontally in the crop.
 4. the same seed gives identical output in every arm; another seed differs; arms built from the same stream share
    their stage geometry, the appearance and clutter arms leave rng in the same state for the appearance draws, and
    their images are byte-identical away from the clutter (so the clutter arm differs from the appearance arm only
    by the clutter).
 5. speed (after JIT warm-up), clutter arm at 576 x 768, one process: per-crop time printed; target <= 0.4 s.
 6. contact sheets for the three arms (look at them; they are synthetic).
 7. label conventions: id and part ranges, the target's stage parts, grey outside the frame.
 8. clutter placement (decision 9), checked on every emitted clutter prism with exact distances and envelopes
    re-derived from the base prisms: inside the slab and outside the openings, > 0.10 m from stage envelopes and core
    walls, >= 0.6 m from the camera, >= 0.05 m between items, no prism into a beam, joint or the slab; 600 draws.
 9. camera stage scale (decision 14a): sensor noise is correlated after a narrow window's enlargement and white for
    a wide window; grey outside the frame; rng use depends only on the window.
10. pose check and redraw rule (decision 10): visibility() equals render_crop's static_vis_frac; static visibility
    just below 0.5 gets all 20 draws and keeps the best; below 0.49 the first draw is kept.
11. palette ranges: per-element concrete lightness 0.45-0.80 and warmth -0.15..1.0.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEV = ROOT / "work" / "out" / "cmp728" / "dev"
sys.path.insert(0, str(HERE))
import croprule  # noqa: E402
import sim_render as S  # noqa: E402

REPORT = {}
KEYS = S._site()["keys"]
TN = S.T_NEAR


# ------------------------------------------------------------------------------------------------ helpers
def write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def random_scene(k: int, arm: str, out_wh, seed=777, wide=True, stage=None):
    """A random scene: random target, stage, storey (slab alternating), D7 pose with wider pitch / roll / heading."""
    r0 = np.random.default_rng([seed, k])
    key = KEYS[int(r0.integers(0, len(KEYS)))]
    stage = stage or S.CLASSES[k % 3]
    storey = S.sample_storey(r0)
    storey["slab_above"] = bool(k % 2 == 0)
    while True:
        cam = S.sample_camera(key, r0)
        if wide:
            cam["pitch_deg"] = float(r0.uniform(-10, 15))
            cam["roll_deg"] = float(r0.uniform(-8, 8))
            cam["psi"] += math.radians(float(r0.uniform(-10, 10)))
        win = S.crop_window(key, cam)
        if win is not None:
            break
    static = S.make_static_scene(storey, r0)
    stages = S.sample_stages(key, stage, r0)
    rng = np.random.default_rng([seed, k, 1])
    scene = S.build_prisms(static, stages, arm, rng, cam, key)
    out = S.render_crop(scene, cam, win, arm, rng, key, out_wh=out_wh)
    return scene, cam, win, out


def brute_force(scene, camera, window, W, H, chunk=160, solo_only=False):
    """Independent reference: per-pixel nearest hit over every face of every prism (numpy), planes by matplotlib.
    Returns (inst, part, depth, solo entry depth, occluder depth, occluder instance) maps; with solo_only, only the
    solo entry depth map."""
    from matplotlib.path import Path as MPath
    A = S.scene_prisms(scene)
    R = croprule.cam_matrix(camera["psi"], math.radians(camera["pitch_deg"]), math.radians(camera["roll_deg"]))
    O = np.array([camera["x"], camera["y"], camera["cam_h"]], float)
    x0, y0, x1, y1 = window
    jj, ii = np.meshgrid(np.arange(W), np.arange(H))
    u = x0 + (jj + 0.5) * (x1 - x0) / W
    v = y0 + (ii + 0.5) * (y1 - y0) / H
    cam_dirs = np.stack([(u - 960.0) / 976.9, (v - 540.0) / 976.9, np.ones_like(u)], -1).reshape(-1, 3)
    D = cam_dirs @ R                                   # row i = R.T @ cam_dirs[i]
    inframe = ((u >= 0) & (u < 1920) & (v >= 0) & (v < 1080)).ravel()

    def nearest(verts_list, z0s, z1s):
        P = len(verts_list)
        NV = max(len(p) for p in verts_list)
        best_t = np.full(len(D), np.inf)
        best_p = np.full(len(D), -1)
        with np.errstate(divide="ignore", invalid="ignore"):
            for c0 in range(0, P, chunk):
                idx = np.arange(c0, min(P, c0 + chunk))
                C = len(idx)
                nv = np.array([len(verts_list[p]) for p in idx])
                V = np.full((C, NV, 2), np.nan)
                for r, p in enumerate(idx):
                    q = np.asarray(verts_list[p], float)
                    area = 0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
                    V[r, :len(q)] = q if area > 0 else q[::-1]          # orient here, independently
                z0 = np.asarray(z0s, float)[idx]
                z1 = np.asarray(z1s, float)[idx]
                tb = np.full((len(D), C), np.inf)
                normals = []
                for k in range(NV):
                    a = V[:, k]
                    b = V[np.arange(C), np.where(k + 1 < nv, k + 1, 0)]
                    e = b - a
                    L = np.hypot(e[:, 0], e[:, 1])
                    eh = e / L[:, None]
                    n = np.c_[eh[:, 1], -eh[:, 0]]                       # outward for counter-clockwise
                    normals.append((a, n, nv > k))
                    if not (nv > k).any():
                        continue
                    den = D[:, :2] @ n.T
                    t = (((a - O[:2]) * n).sum(1))[None, :] / den
                    px = O[0] + t * D[:, 0:1]
                    py = O[1] + t * D[:, 1:2]
                    pz = O[2] + t * D[:, 2:3]
                    s = (px - a[:, 0]) * eh[:, 0] + (py - a[:, 1]) * eh[:, 1]
                    ok = (den < 0) & (t >= TN) & (s >= 0) & (s <= L) & (pz >= z0) & (pz <= z1)
                    tb = np.where(ok & (t < tb), t, tb)
                for zc, cond in ((z1, (D[:, 2:3] < 0) & (O[2] > z1)[None, :]),
                                 (z0, (D[:, 2:3] > 0) & (O[2] < z0)[None, :])):
                    t = (zc[None, :] - O[2]) / D[:, 2:3]
                    px = O[0] + t * D[:, 0:1]
                    py = O[1] + t * D[:, 1:2]
                    inside = np.ones_like(t, bool)
                    for a, n, valid in normals:
                        dd = (px - a[:, 0]) * n[:, 0] + (py - a[:, 1]) * n[:, 1]
                        inside &= (dd <= 0) | ~valid[None, :]
                    ok = cond & (t >= TN) & inside
                    tb = np.where(ok & (t < tb), t, tb)
                cmin = tb.min(1)
                carg = tb.argmin(1)
                better = cmin < best_t
                best_t[better] = cmin[better]
                best_p[better] = idx[carg[better]]
        return best_t, best_p

    B = scene["bim"]
    if solo_only:
        ts, _ = nearest([B["verts"]], B["z0"], B["z1"])
        return np.where(inframe, ts, np.inf).reshape(H, W)
    polys = [A["verts"][A["vstart"][p]:A["vstart"][p + 1]] for p in range(A["n"])]
    best_t, best_p = nearest(polys, A["z0"], A["z1"])
    inst = np.where(best_p >= 0, A["inst"][np.maximum(best_p, 0)], S.ID_SKY)
    part = np.where(best_p >= 0, A["part"][np.maximum(best_p, 0)], S.P_SKY)
    depth = best_t.copy()
    site = S._site()
    slab = MPath(site["outline"])
    opens = [MPath(o) for o in site["openings"]]
    st = scene["storey"]
    with np.errstate(divide="ignore", invalid="ignore"):
        for which in ("floor", "ceiling"):
            if which == "floor":
                m = D[:, 2] < 0
                t = -O[2] / D[:, 2]
            else:
                m = (D[:, 2] > 0) & st["slab_above"]
                t = (st["slab_soffit"] - O[2]) / D[:, 2]
            m = m & (t < best_t)
            pts = O[None, :2] + t[:, None] * D[:, :2]
            pts = np.where(m[:, None], pts, 0.0)
            in_slab = slab.contains_points(pts)
            in_open = np.zeros(len(D), bool)
            for o in opens:
                in_open |= o.contains_points(pts)
            if which == "floor":
                hit = m & in_slab
                inst = np.where(hit, np.where(in_open, S.ID_VOID, S.ID_FLOOR), inst)
                part = np.where(hit, np.where(in_open, S.P_VOID, S.P_FLOOR), part)
            else:
                hit = m & in_slab & ~in_open
                inst = np.where(hit, S.ID_CEILING, inst)
                part = np.where(hit, S.P_CEILING, part)
            depth = np.where(hit, t, depth)
            best_p = np.where(hit, -1, best_p)
    inst = np.where(inframe, inst, S.ID_OUTSIDE).reshape(H, W)
    part = np.where(inframe, part, S.P_NONE).reshape(H, W)
    occluder_t = np.where(best_p >= 0, best_t, np.inf).reshape(H, W)
    occluder_inst = np.where(best_p >= 0, A["inst"][np.maximum(best_p, 0)], -1).reshape(H, W)
    if scene["band"] is not None:            # image-space band, inside the virtual frame only
        xa, xb, ya = S.band_rect(scene["band"], W, H)
        bm = np.zeros((H, W), bool)
        bm[ya:, xa:xb] = True
        bm &= inframe.reshape(H, W)
        inst[bm] = S.BAND_ID
        part[bm] = S.P_BAND
        occluder_t[bm] = 0.0
        occluder_inst[bm] = S.BAND_ID
    ts, _ = nearest([B["verts"]], B["z0"], B["z1"])
    ts = np.where(inframe, ts, np.inf).reshape(H, W)
    return inst, part, depth.reshape(H, W), ts, occluder_t, occluder_inst


def look_scene(key, stage, storey, camera, arm, seed=5):
    static = S.make_static_scene(storey)
    stages = S.sample_stages(key, stage, np.random.default_rng(seed))
    rng = np.random.default_rng([seed, 1])
    return static, stages, rng


def solo_static(key, stage, storey):
    """A static scene with only the target (no other element, core wall, beam or joint)."""
    st = S.make_static_scene(storey)
    st = dict(st, elements=[e for e in st["elements"] if e["key"] == key], core_walls=[], beams=[], joints=[])
    return st, {key: stage}


def facing_camera(key, dist, side=-1, h=1.45):
    """A level camera on the target's local v axis at `dist` m from its centre, looking at it face-on."""
    e = S._site()["elements"][KEYS.index(key)]
    c = e["center"] + side * dist * e["v"]
    psi = math.atan2(e["center"][1] - c[1], e["center"][0] - c[0])
    return {"x": float(c[0]), "y": float(c[1]), "psi": psi, "cam_h": h, "pitch_deg": 0.0, "roll_deg": 0.0}, e


# ------------------------------------------------------------------------------------------------ tests
def test_1_brute_force_agreement():
    W, H = 72, 96
    tot = agree = 0
    part_agree = 0
    depth_err = 0.0
    solo_err = vis_err = 0
    per = []
    for k in range(20):
        scene, cam, win, out = random_scene(k, "clutter", (W, H))
        inst, part, depth, ts, occ_t, occ_i = brute_force(scene, cam, win, W, H)
        same = out["inst"] == inst
        tot += same.size
        agree += int(same.sum())
        part_agree += int((out["part"] == part).sum())
        prism = same & (inst >= 0) & (inst != S.BAND_ID)
        if prism.any():          # relative error; the rendered depth map is float32
            rel = np.abs(out["depth"][prism] - depth[prism]) / np.maximum(depth[prism], 1.0)
            depth_err = max(depth_err, float(rel.max()))
        solo = np.isfinite(ts)
        occ = solo & (occ_i != scene["target_id"]) & (occ_i != -1) & (occ_t < ts - S.OCC_MARGIN)
        solo_err = max(solo_err, abs(int(solo.sum()) - out["solo_px"]))
        vis_err = max(vis_err, abs(int(solo.sum() - occ.sum()) - out["vis_px"]))
        assert abs(int(solo.sum()) - out["solo_px"]) <= max(2, 0.005 * out["solo_px"]), (k, solo.sum(), out["solo_px"])
        assert abs(int(solo.sum() - occ.sum()) - out["vis_px"]) <= max(2, 0.005 * out["solo_px"]), k
        per.append({"k": k, "target": scene["target_key"], "stage": scene["stages"][scene["target_key"]],
                    "slab_above": scene["storey"]["slab_above"], "n_prisms": int(S.scene_prisms(scene)["n"]),
                    "n_clutter": int(scene["clutter"]["n"]), "band": scene["band"] is not None,
                    "pitch": round(cam["pitch_deg"], 2), "roll": round(cam["roll_deg"], 2),
                    "agree": round(float(same.mean()), 5), "vis_frac": round(out["vis_frac"], 4)})
    share = agree / tot
    REPORT["brute_force"] = {"pixels": tot, "inst_agreement": share, "part_agreement": part_agree / tot,
                             "max_depth_rel_err": depth_err, "max_solo_px_diff": solo_err,
                             "max_vis_px_diff": vis_err, "scenes": per}
    print("   brute force: inst agreement %.5f (%d / %d px), part %.5f, max relative depth diff %.1e, "
          "max solo / visible px diff %d / %d" % (share, agree, tot, part_agree / tot, depth_err, solo_err, vis_err))
    assert share >= 0.999, share
    assert depth_err < 1e-6, depth_err


def test_2_vis_frac_constructed():
    storey = {"beam_soffit": 2.6, "slab_soffit": 3.05, "slab_above": False}
    key = "S9010"
    res = {}
    # (a) target alone, unoccluded
    static, stages = solo_static(key, "concrete", storey)
    cam, e = facing_camera(key, 4.0)
    win = S.crop_window(key, cam)
    rng = np.random.default_rng(1)
    sc = S.build_prisms(static, stages, "plain", rng, cam, key)
    o = S.render_crop(sc, cam, win, "plain", rng, key)
    assert o["solo_px"] > 10000 and o["vis_frac"] == 1.0 and o["occluded_by"] == "none", o["vis_frac"]
    res["unoccluded"] = o["vis_frac"]
    # (b) a thin wall from the camera-target centre line to the left covers half of the target (element / clutter)
    cxy = np.array([cam["x"], cam["y"]])
    fwd = (e["center"] - cxy) / np.linalg.norm(e["center"] - cxy)
    left = np.array([-fwd[1], fwd[0]])
    q = cxy + 2.0 * fwd
    wall = np.array([q, q + 3.0 * left, q + 3.0 * left + 0.05 * fwd, q + 0.05 * fwd])
    for inst, expect in ((60, "element"), (1500, "clutter")):
        sc = S.build_prisms(static, stages, "plain", np.random.default_rng(1), cam, key)
        S.add_prisms(sc, [wall], 0.0, 10.0, inst, S.P_MATERIAL_STACK)
        o = S.render_crop(sc, cam, win, "plain", np.random.default_rng(1), key)
        assert abs(o["vis_frac"] - 0.5) < 0.02 and o["occluded_by"] == expect, (o["vis_frac"], o["occluded_by"])
        res["half_wall_" + expect] = o["vis_frac"]
    # (c) element on the left quarter plus clutter on the right quarter -> both
    sc = S.build_prisms(static, stages, "plain", np.random.default_rng(1), cam, key)
    o4 = 0.25 * e["A"]          # at half the distance, the target's quarter points (+-A/2) are at +-A/4
    w_left = np.array([q + o4 * left, q + 3.0 * left, q + 3.0 * left + 0.05 * fwd, q + o4 * left + 0.05 * fwd])
    w_right = np.array([q - 3.0 * left, q - o4 * left, q - o4 * left + 0.05 * fwd, q - 3.0 * left + 0.05 * fwd])
    S.add_prisms(sc, [w_left], 0.0, 10.0, 60, S.P_CORE_WALL)
    S.add_prisms(sc, [w_right], 0.0, 10.0, 1500, S.P_MATERIAL_STACK)
    o = S.render_crop(sc, cam, win, "plain", np.random.default_rng(1), key)
    assert o["occluded_by"] == "both" and abs(o["vis_frac"] - 0.5) < 0.03, (o["occluded_by"], o["vis_frac"])
    assert abs(o["occ_element_px"] - o["occ_clutter_px"]) < 0.03 * o["solo_px"]
    res["both"] = o["vis_frac"]
    # (d) an occluder behind the target does not count
    behind = e["center"] + 1.0 * fwd
    wb = np.array([behind - 2 * left, behind + 2 * left, behind + 2 * left + 0.1 * fwd, behind - 2 * left + 0.1 * fwd])
    sc = S.build_prisms(static, stages, "plain", np.random.default_rng(1), cam, key)
    S.add_prisms(sc, [wb], 0.0, 10.0, 1500, S.P_MATERIAL_STACK)
    o = S.render_crop(sc, cam, win, "plain", np.random.default_rng(1), key)
    assert o["vis_frac"] == 1.0 and o["occluded_by"] == "none"
    assert (o["inst"] == 1500).any()                          # visible around the target, but not an occluder
    res["behind"] = o["vis_frac"]
    # (e) starter bars: seeing the background between the bars is not occlusion, also with a wall behind
    static_b, stages_b = solo_static(key, "starter_bars", storey)
    sc = S.build_prisms(static_b, stages_b, "plain", np.random.default_rng(2), cam, key)
    S.add_prisms(sc, [wb], 0.0, 10.0, 1500, S.P_MATERIAL_STACK)
    o = S.render_crop(sc, cam, win, "plain", np.random.default_rng(2), key)
    tgt = o["inst"] == sc["target_id"]
    assert o["vis_frac"] == 1.0 and o["occluded_by"] == "none" and 0 < tgt.sum() < 0.2 * o["solo_px"], tgt.sum()
    res["starter_bars_see_through"] = o["vis_frac"]
    # (f) the foreground band counts as clutter occlusion (left half of the crop -> about half of the target)
    sc = S.build_prisms(static, stages, "plain", np.random.default_rng(1), cam, key)
    sc["band"] = {"side": 0, "frac": 0.5, "ya": 0.0, "grey": 90.0}
    o = S.render_crop(sc, cam, win, "plain", np.random.default_rng(1), key)
    assert o["occluded_by"] == "clutter" and abs(o["vis_frac"] - 0.5) < 0.03, o["vis_frac"]
    infr = o["inst"][:, :288] != S.ID_OUTSIDE
    assert infr.mean() > 0.9 and (o["inst"][:, :288][infr] == S.BAND_ID).all()
    assert (o["bgr"][:, :288][infr] == 90).all() and (o["bgr"][:, :288][~infr] == 128).all()
    res["band_half"] = o["vis_frac"]
    REPORT["vis_constructed"] = res
    print("   " + ", ".join("%s %.4f" % kv for kv in res.items()))


def test_3_window_and_centring():
    elements = croprule.load_elements()           # croprule's own table (not sim_render's cache)
    cam_ref = croprule.Camera()
    n = 0
    off = []
    for k in range(40):
        r = np.random.default_rng([31, k])
        key = KEYS[int(r.integers(0, len(KEYS)))]
        cam = S.sample_camera(key, r)
        win = S.crop_window(key, cam)
        R = croprule.cam_matrix(cam["psi"], math.radians(cam["pitch_deg"]), math.radians(cam["roll_deg"]))
        C = np.array([cam["x"], cam["y"], cam["cam_h"]])
        sp = croprule.silhouette_points(elements[key]["corners"], elements[key]["center"], C, R, cam_ref)
        ref = None if sp is None else croprule.window_of(*sp)
        assert win == (None if ref is None else [int(x) for x in ref]), (key, win, ref)
        if win is None:
            continue
        n += 1
        assert (win[2] - win[0]) * 4 == (win[3] - win[1]) * 3          # 3:4
        if k < 12:
            storey = S.sample_storey(r)
            static = S.make_static_scene(storey)
            stages = S.sample_stages(key, "concrete", r)
            sc = S.build_prisms(static, stages, "plain", r, cam, key)
            o = S.render_crop(sc, cam, win, "plain", r, key, out_wh=(144, 192))
            assert o["window"] == win
            box = croprule.item_box(*sp)
            cx = (0.5 * (box[0] + box[2]) - win[0]) / (win[2] - win[0])          # box centre, share of width
            assert abs(cx - 0.5) < 0.01, cx
            # the target's solo mask (z 0..beam soffit) is centred within a few per cent
            ts = brute_force(sc, cam, win, 144, 192, solo_only=True)
            cols = np.nonzero(np.isfinite(ts).any(0))[0]
            if len(cols) and win[0] >= 0 and win[2] <= 1920:
                mid = 0.5 * (cols.min() + cols.max() + 1) / 144.0
                off.append(abs(mid - 0.5))
                assert abs(mid - 0.5) < 0.06, (key, mid)
    REPORT["window"] = {"checked": n, "max_solo_centre_offset_share": max(off) if off else None}
    print("   %d windows identical to croprule; max solo-mask centre offset %.3f of the crop width" % (n, max(off)))


def test_4_determinism_and_stream_alignment():
    for arm in S.ARMS:
        a = random_scene(3, arm, (192, 256), seed=99, wide=False)[3]
        b = random_scene(3, arm, (192, 256), seed=99, wide=False)[3]
        for f in ("bgr", "inst", "part", "depth"):
            assert np.array_equal(a[f], b[f]), (arm, f)
        for f in ("solo_px", "vis_px", "vis_frac", "occluded_by", "clutter_tries", "jpeg_q"):
            assert a[f] == b[f], (arm, f)
        c = random_scene(4, arm, (192, 256), seed=99, wide=False)[3]
        assert not np.array_equal(a["bgr"], c["bgr"])
    # pose-matched arms: identical stage geometry; appearance and clutter leave rng in the same state
    r0 = np.random.default_rng(5)
    key = "S9015"
    storey = S.sample_storey(r0)
    cam = S.sample_camera(key, r0)
    static = S.make_static_scene(storey)
    stages = S.sample_stages(key, "formwork", r0)
    scenes, states = {}, {}
    for arm in S.ARMS:
        rng = np.random.default_rng([5, 1])
        scenes[arm] = S.build_prisms(static, stages, arm, rng, cam, key)
        states[arm] = rng.bit_generator.state
    for arm in ("appearance", "clutter"):
        for f in ("verts", "z0", "z1", "inst", "part", "mat", "var"):
            assert np.array_equal(scenes["plain"]["base"][f], scenes[arm]["base"][f]), (arm, f)
        assert states[arm] == states["plain"]
    assert scenes["clutter"]["clutter"]["n"] > 0 and scenes["appearance"]["clutter"]["n"] == 0
    # ... so the appearance and clutter images are identical away from the clutter (blur and resampling reach at
    # most ~12 px; 30 px margin), when the clutter draw has no foreground band
    import cv2
    same_px = []
    for k in range(6):
        r0 = np.random.default_rng([66, k])
        key = KEYS[int(r0.integers(0, len(KEYS)))]
        storey = S.sample_storey(r0)
        cam = S.sample_camera(key, r0)
        win = S.crop_window(key, cam)
        static = S.make_static_scene(storey)
        stages = S.sample_stages(key, S.CLASSES[k % 3], r0)
        outs = {}
        for arm in ("appearance", "clutter"):
            rng = np.random.default_rng([66, k, 1])
            sc = S.build_prisms(static, stages, arm, rng, cam, key)
            outs[arm] = S.render_crop(sc, cam, win, arm, rng, key)
        if outs["clutter"]["band"]:
            continue
        near = cv2.dilate(((outs["clutter"]["inst"] >= S.CLUTTER_ID0) |
                           (outs["clutter"]["inst"] != outs["appearance"]["inst"])).astype(np.uint8),
                          np.ones((61, 61), np.uint8)) > 0
        far = ~near
        assert far.mean() > 0.05
        assert np.array_equal(outs["appearance"]["bgr"][far], outs["clutter"]["bgr"][far]), k
        assert outs["appearance"]["jpeg_q"] == outs["clutter"]["jpeg_q"]
        same_px.append(float(far.mean()))
    assert len(same_px) >= 3
    REPORT["determinism"] = {"status": "ok", "appearance_vs_clutter_identical_share_away_from_clutter": same_px}


def test_5_speed():
    W, H = S.OUT_WH
    random_scene(0, "clutter", (W, H), seed=4242)            # JIT warm-up (and numba cache load)
    t_render, t_total, tries = [], [], []
    for k in range(1, 16):
        r0 = np.random.default_rng([4242, k])
        key = KEYS[int(r0.integers(0, len(KEYS)))]
        t0 = time.perf_counter()
        storey = S.sample_storey(r0)
        cam = S.sample_camera(key, r0)
        static = S.make_static_scene(storey, r0)
        stages = S.sample_stages(key, S.CLASSES[k % 3], r0)
        rng = np.random.default_rng([4242, k, 1])
        sc = S.build_prisms(static, stages, "clutter", rng, cam, key)
        win = S.crop_window(key, cam)
        t1 = time.perf_counter()
        o = S.render_crop(sc, cam, win, "clutter", rng, key)
        t2 = time.perf_counter()
        S.encode_crop(o)
        t3 = time.perf_counter()
        t_render.append(t2 - t1)
        t_total.append(t3 - t0)
        tries.append(o["clutter_tries"])
    res = {"n": len(t_total), "render_crop_s": {"median": float(np.median(t_render)), "mean": float(np.mean(t_render)),
                                                "max": float(np.max(t_render))},
           "per_crop_total_s": {"median": float(np.median(t_total)), "mean": float(np.mean(t_total)),
                                "max": float(np.max(t_total))},
           "clutter_tries": tries, "target_s": 0.4}
    REPORT["speed_clutter_arm_576x768"] = res
    print("   clutter arm 576x768, one process: render_crop median %.3f s (mean %.3f, max %.3f); whole sample "
          "(pose + scene + window + render + JPEG) median %.3f s (mean %.3f, max %.3f); target <= 0.4 s: %s"
          % (res["render_crop_s"]["median"], res["render_crop_s"]["mean"], res["render_crop_s"]["max"],
             res["per_crop_total_s"]["median"], res["per_crop_total_s"]["mean"], res["per_crop_total_s"]["max"],
             "met" if res["per_crop_total_s"]["mean"] <= 0.4 else "MISSED"))
    assert res["per_crop_total_s"]["mean"] <= 0.4


def _label(img, lines):
    import cv2
    y = 18
    for t in lines:
        (w, h), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.rectangle(img, (2, y - h - 3), (6 + w, y + 4), (0, 0, 0), -1)
        cv2.putText(img, t, (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        y += h + 8
    return img


def test_6_contact_sheets():
    import cv2
    DEV.mkdir(parents=True, exist_ok=True)
    samples = []
    k = 0
    for ci, stage in enumerate(S.CLASSES):
        got = 0
        while got < 8:
            r0 = np.random.default_rng([20261128, 600 + k])
            k += 1
            key = KEYS[int(r0.integers(0, len(KEYS)))]
            storey = S.sample_storey(r0)
            cam = S.sample_camera(key, r0, d_range=(1.5, 9.0))
            win = S.crop_window(key, cam)
            static = S.make_static_scene(storey, r0)
            stages = S.sample_stages(key, stage, r0)
            sc = S.build_prisms(static, stages, "plain", np.random.default_rng(0), cam, key)
            if S.visibility(sc, cam, win, key)["vis_frac"] < 0.5:              # D7: static visibility >= 0.5
                continue
            samples.append((key, stage, storey, cam, win, static, stages, 600 + k - 1))
            got += 1
    tw, th = 288, 384
    meta = []
    for arm in S.ARMS:
        tiles = []
        rows = []
        for (key, stage, storey, cam, win, static, stages, sk) in samples:
            rng = np.random.default_rng([20261128, sk, 1])
            sc = S.build_prisms(static, stages, arm, rng, cam, key)
            o = S.render_crop(sc, cam, win, arm, rng, key)
            jpg = cv2.imdecode(np.frombuffer(S.encode_crop(o), np.uint8), cv2.IMREAD_COLOR)
            tile = cv2.resize(jpg, (tw, th), interpolation=cv2.INTER_AREA)
            e = S._site()["elements"][KEYS.index(key)]
            d = float(np.hypot(cam["x"] - e["center"][0], cam["y"] - e["center"][1]))
            _label(tile, ["%s %s" % (stage, key), "d %.1f m %s vis %.2f %s" % (
                d, "slab" if storey["slab_above"] else "open", o["vis_frac"], o["occluded_by"])])
            tiles.append(tile)
            rows.append({"sample": sk, "target": key, "stage": stage, "distance_m": round(d, 3), "camera": cam,
                         "storey": storey, "window": win, "vis_frac": o["vis_frac"], "occluded_by": o["occluded_by"],
                         "clutter_tries": o["clutter_tries"], "jpeg_q": o["jpeg_q"],
                         "stage_map_sha256": S.stage_map_hash(stages)})
        sheet = np.vstack([np.hstack(tiles[r * 6:(r + 1) * 6]) for r in range(4)])
        p = DEV / ("sim_samples_%s.jpg" % arm)
        ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        assert ok
        write_atomic(p, buf.tobytes())
        side = {"arm": arm, "layout": "4 rows x 6 columns; rows 1-2 cover starter_bars (8), then formwork (8), then "
                                      "concrete (8), in reading order", "samples": rows,
                "script_sha256": sha256_file(__file__), "provenance": S.provenance()}
        write_atomic(DEV / ("sim_samples_%s.json" % arm), json.dumps(side, indent=1, default=float).encode())
        meta.append(str(p.relative_to(ROOT)))
    REPORT["contact_sheets"] = meta
    print("   wrote " + ", ".join(meta))


def test_7_label_conventions():
    for k, stage in enumerate(S.CLASSES):
        scene, cam, win, o = random_scene(10 + k, "clutter", (288, 384), seed=55, wide=False, stage=stage)
        inst, part = o["inst"], o["part"]
        assert inst.dtype == np.int32 and part.dtype == np.uint8 and o["depth"].dtype == np.float32
        assert o["bgr"].shape == (384, 288, 3) and o["bgr"].dtype == np.uint8
        ok_inst = ((inst >= 0) & (inst <= 54)) | ((inst >= 100) & (inst < 1000)) | ((inst >= 1000) & (inst < 2000)) \
            | (inst == 2000) | np.isin(inst, [-2, -3, -4, -5, -6])
        assert ok_inst.all()
        assert part.max() <= 18
        tid = scene["target_id"]
        tparts = set(np.unique(part[inst == tid]).tolist())
        allowed = {"concrete": {1, 5}, "formwork": {2, 3, 4}, "starter_bars": {1, 5, 6}}[stage]
        assert tparts and tparts <= allowed, (stage, tparts)
        out = inst == S.ID_OUTSIDE
        assert (part[out] == 0).all() and (o["bgr"][out] == 128).all() and np.isinf(o["depth"][out]).all()
        assert (part[inst == S.BAND_ID] == S.P_BAND).all() and (o["depth"][inst == S.BAND_ID] == 0).all()
        cl = (inst >= 1000) & (inst < 2000)
        assert np.isin(part[cl], [7, 8, 9, 10, 11]).all()
        assert np.isin(part[(inst >= 100) & (inst < 1000)], [12]).all()
        assert np.isin(part[(inst >= 51) & (inst <= 54)], [17]).all()
        assert set(scene["key_to_id"]) == set(KEYS) and scene["id_to_key"][tid] == scene["target_key"]
    REPORT["labels"] = "ok"


def _envelopes(scene):
    """Stage envelope of every element, re-derived here from the scene's base prisms: the bounding rectangle, in the
    element's local frame, of all its prisms and its footprint (sim_render decision 9)."""
    from shapely.geometry import Polygon
    base = scene["base"]
    out = []
    for e in S._site()["elements"]:
        idx = np.nonzero(base["inst"] == e["id"])[0]
        P = np.concatenate([base["verts"][base["vstart"][p]:base["vstart"][p + 1]] for p in idx] + [e["corners"]])
        lu, lv = (P - e["center"]) @ e["u"], (P - e["center"]) @ e["v"]
        loc = np.array([[lu.min(), lv.min()], [lu.max(), lv.min()], [lu.max(), lv.max()], [lu.min(), lv.max()]])
        out.append(Polygon(e["center"] + loc[:, :1] * e["u"] + loc[:, 1:] * e["v"]))
    return out


def test_8_clutter_placement():
    """Every emitted clutter prism, not only the outline the placer saw, obeys decision 9. Checked independently of the
    placer with exact shapely distances: inside the slab and outside the openings (built here from site_geom),
    >= 0.10 m from every element's stage envelope (re-derived from the base prisms) and from the core walls,
    >= 0.6 m from the camera, >= 0.05 m between items (an item = all prisms of one clutter instance id), and no prism
    reaches into a beam, joint or the slab (z1 <= beam soffit where its footprint overlaps a beam or joint, else
    <= slab soffit; z0 >= 0). 150 scenes x 4 draws (the first draw and 3 redraws). Before the bearer fix this seed
    gave 2 bearer prisms within 0.10 m of an envelope and 12 item pairs closer than 0.05 m."""
    import site_geom
    from collections import Counter
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union
    free = Polygon(site_geom.slab_outline(S.SIM_FLOOR)).difference(
        unary_union([Polygon(o) for o in site_geom.openings()]))
    bad = Counter({k: 0 for k in ("outside_slab_or_in_opening", "near_element_or_core", "near_camera",
                                  "items_too_close", "into_beam_or_slab")})
    worst = {"element_m": np.inf, "camera_m": np.inf, "item_m": np.inf}
    mats = Counter()
    n_items = n_draws = 0
    for k in range(150):
        r0 = np.random.default_rng([808, k])
        key = KEYS[int(r0.integers(0, len(KEYS)))]
        storey = S.sample_storey(r0)
        cam = S.sample_camera(key, r0)
        static = S.make_static_scene(storey, r0)
        stages = S.sample_stages(key, S.CLASSES[k % 3], r0)
        sc = S.build_prisms(static, stages, "clutter", np.random.default_rng([808, k, 1]), cam, key)
        block = unary_union(_envelopes(sc) + [Polygon(w["poly"]) for w in static["core_walls"]])
        beams = None
        if storey["slab_above"]:
            beams = unary_union([Polygon(b["poly"]) for b in static["beams"]] +
                                [Polygon(j["poly"]) for j in static["joints"]])
        cpt = Point(cam["x"], cam["y"])
        for d in range(4):
            if d:
                S._redraw_clutter(sc)
            cl = sc["clutter"]
            n_draws += 1
            items = {}
            for p in range(cl["n"]):
                q = Polygon(cl["verts"][cl["vstart"][p]:cl["vstart"][p + 1]])
                items.setdefault(int(cl["inst"][p]), []).append(q)
                mats[int(cl["mat"][p])] += 1
                de, dc = q.distance(block), q.distance(cpt)
                worst["element_m"] = min(worst["element_m"], de)
                worst["camera_m"] = min(worst["camera_m"], dc)
                bad["outside_slab_or_in_opening"] += not free.contains(q)
                bad["near_element_or_core"] += de < S.CLEAR_ELEM
                bad["near_camera"] += dc < S.CLEAR_CAM
                zmax = storey["beam_soffit"] if beams is not None and beams.intersects(q) else storey["slab_soffit"]
                bad["into_beam_or_slab"] += not (0.0 <= cl["z0"][p] < cl["z1"][p] <= zmax + 1e-9)
            U = [unary_union(v) for v in items.values()]
            n_items += len(U)
            for a in range(len(U)):
                for b in range(a + 1, len(U)):
                    dd = U[a].distance(U[b])
                    worst["item_m"] = min(worst["item_m"], dd)
                    bad["items_too_close"] += dd < S.CLEAR_ITEM
    names = {S.M_TIMBER: "bearer", S.M_PROP: "prop_tube", S.M_PLATE: "prop_plate", S.M_PSTACK: "panel_stack",
             S.M_BUNDLE: "rebar_bundle", S.M_PALLET: "pallet", S.M_BAG: "bags", S.M_CLOTH: "worker_legs",
             S.M_VEST: "worker_vest", S.M_SKIN: "worker_head", S.M_HELMET: "worker_helmet"}
    REPORT["clutter_placement"] = {"draws": n_draws, "items": n_items, "prisms": int(sum(mats.values())),
                                   "prisms_by_kind": {names.get(m, str(m)): c for m, c in sorted(mats.items())},
                                   "violations": dict(bad), "min_distance_m": worst}
    print("   %d draws, %d items, %d prisms (%d bearers); violations %s; min distances element %.3f m, camera %.3f m, "
          "item %.4f m" % (n_draws, n_items, sum(mats.values()), mats[S.M_TIMBER], dict(bad), worst["element_m"],
                           worst["camera_m"], worst["item_m"]))
    assert mats[S.M_TIMBER] > 100 and mats[S.M_PROP] > 100 and mats[S.M_HELMET] > 50, mats   # rules exercised
    assert not any(bad.values()), dict(bad)


def test_9_camera_stage_scale():
    """Decision 14a: for a window narrower than the output, syn_render.photometric runs at the window's native size
    and the result is enlarged with INTER_CUBIC, as croprule.cut enlarges a real frame. So the sensor noise on a flat
    image comes out spatially correlated (high lag-1 autocorrelation of the high-passed output), and for a window
    wider than the output it stays white (near 0). Output pixels outside the frame are exactly grey, and the rng use
    depends only on the window, not on the image (the appearance and clutter arms stay aligned)."""
    import cv2
    W, H = S.OUT_WH
    flat = np.full((H, W, 3), 140, np.uint8)
    inside = np.zeros((H, W), np.int8)                         # K_PRISM everywhere: every pixel inside the frame

    def lag1(img):
        x = img[..., 1].astype(float)
        r = (x - cv2.GaussianBlur(x, (0, 0), 6))[20:-20, 20:-20]          # high-pass removes the vignette
        a, b = r[:, :-1].ravel(), r[:, 1:].ravel()
        return None if a.std() < 1e-6 or b.std() < 1e-6 else float(np.corrcoef(a, b)[0, 1])

    res = {}
    narrow, wide = [800, 300, 1124, 732], [600, 0, 1320, 960]     # 324 and 720 px wide, both 3:4
    for name, win in (("narrow_324px", narrow), ("wide_720px", wide)):
        cs = [lag1(S._camera_stage(flat.copy(), win, inside, np.random.default_rng([9, s]))) for s in range(12)]
        res[name] = float(np.median([c for c in cs if c is not None]))
    assert res["narrow_324px"] > 0.4 and abs(res["wide_720px"]) < 0.15, res
    # grey outside the frame (window partly left of the frame)
    win = [-150, 300, 174, 732]
    u = win[0] + (np.arange(W) + 0.5) * (win[2] - win[0]) / W
    out = np.broadcast_to((u < 0)[None, :], (H, W))
    img = flat.copy()
    img[out] = 128
    o = S._camera_stage(img, win, np.where(out, S.K_OUT, S.K_PRISM).astype(np.int8), np.random.default_rng(3))
    assert out.any() and (o[out] == 128).all()
    # rng use depends on the window only
    for win in (narrow, wide):
        r1, r2 = np.random.default_rng(5), np.random.default_rng(5)
        S._camera_stage(flat.copy(), win, inside, r1)
        S._camera_stage(np.random.default_rng(0).integers(0, 256, (H, W, 3)).astype(np.uint8), win, inside, r2)
        assert r1.bit_generator.state == r2.bit_generator.state
    REPORT["camera_stage_noise_lag1_autocorrelation"] = res
    print("   noise lag-1 autocorrelation: narrow window %.3f, wide window %.3f" % (res["narrow_324px"],
                                                                                  res["wide_720px"]))


def test_10_pose_check_and_redraw_rule():
    """Decision 10: visibility() at its default size returns exactly the static visibility render_crop's redraw rule
    sees. With a hand-made occluder tuned so that the static visibility is just below 0.5, all 20 clutter draws are
    made and the least occluding one is kept; well below 0.49 the first draw is kept (no redraw can help)."""
    vals = []
    for k in range(4):
        r0 = np.random.default_rng([515, k])
        key = KEYS[int(r0.integers(0, len(KEYS)))]
        storey = S.sample_storey(r0)
        cam = S.sample_camera(key, r0)
        win = S.crop_window(key, cam)
        static = S.make_static_scene(storey, r0)
        stages = S.sample_stages(key, S.CLASSES[k % 3], r0)
        rng = np.random.default_rng([515, k, 1])
        sc = S.build_prisms(static, stages, "clutter", rng, cam, key)
        v = S.visibility(sc, cam, win, key)["vis_frac"]
        o = S.render_crop(sc, cam, win, "clutter", rng, key)
        assert v == o["static_vis_frac"], (k, v, o["static_vis_frac"])
        vals.append(v)
    # constructed: S9010 (0.70 m wide) face-on at 4 m and a wall 2 m in front whose edge is shifted until the static
    # visibility is where wanted; at 576 x 768 the target spans 155 columns, so visibility moves in steps of ~0.0065
    storey = {"beam_soffit": 2.6, "slab_soffit": 3.05, "slab_above": True}
    key = "S9010"
    static, stages = solo_static(key, "concrete", storey)       # concrete under a slab: no random geometry
    cam, e = facing_camera(key, 4.0)
    win = S.crop_window(key, cam)
    cxy = np.array([cam["x"], cam["y"]])
    fwd = (e["center"] - cxy) / np.linalg.norm(e["center"] - cxy)
    left = np.array([-fwd[1], fwd[0]])
    q = cxy + 2.0 * fwd

    def scene(delta, seed, arm):
        a = q + delta * left
        wall = np.array([a, q + 3.0 * left, q + 3.0 * left + 0.05 * fwd, a + 0.05 * fwd])
        sc = S.build_prisms(static, stages, arm, np.random.default_rng(seed), cam, key)
        S.add_prisms(sc, [wall], 0.0, 10.0, 60, S.P_CORE_WALL, to="base")
        return sc

    def static_vis(delta):
        return S.visibility(scene(delta, 0, "plain"), cam, win, key)["vis_frac"]

    def delta_below(target):
        """The largest edge shift (to 1e-8 m) whose static visibility is still below target; visibility rises with
        the shift (the wall edge moves away from the target)."""
        lo, hi = -0.3, 0.3
        assert static_vis(lo) < target <= static_vis(hi)
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if static_vis(mid) < target else (lo, mid)
        return lo

    res = {"visibility_equals_static_vis_frac": vals}
    for target, expect_all in ((S.VIS_MIN, True), (0.45, False)):
        d = delta_below(target)
        tries, kept, statics = [], [], []
        for seed in range(3):
            o = S.render_crop(scene(d, seed, "clutter"), cam, win, "clutter", np.random.default_rng([seed, 1]), key)
            statics.append(o["static_vis_frac"])
            tries.append(o["clutter_tries"])
            kept.append(o["vis_frac"])
            assert o["vis_frac"] <= o["static_vis_frac"] + 1e-12
        if expect_all:
            assert all(S.VIS_MIN - S.VIS_TOL <= s < S.VIS_MIN for s in statics), statics
            assert tries == [S.MAX_CLUTTER_TRIES] * 3, tries
        else:
            assert all(s < S.VIS_MIN - S.VIS_TOL for s in statics) and tries == [1, 1, 1], (statics, tries)
        res["static_below_%.2f" % target] = {"static_vis_frac": statics, "clutter_tries": tries,
                                              "kept_vis_frac": kept}
    REPORT["redraw_rule"] = res
    a, b = res["static_below_0.50"], res["static_below_0.45"]
    print("   visibility() == static_vis_frac on %d poses; static %.4f -> tries %s, kept vis %s; static %.4f -> "
          "tries %s" % (len(vals), a["static_vis_frac"][0], a["clutter_tries"],
                        [round(x, 3) for x in a["kept_vis_frac"]], b["static_vis_frac"][0], b["clutter_tries"]))


def test_11_palette_ranges():
    """Issue-4 rule: the per-element concrete colours stay inside the documented sample ranges (lightness 0.45-0.80,
    warmth -0.15..1.0; recovered from rgb = L (1 + 0.07 w, 1 + 0.02 w, 1 - 0.09 w)), over 300 looks."""
    Ls, ws = [], []
    for s in range(300):
        EC = S._sample_look(np.random.default_rng([11, s]))["EC"]
        L = EC[:, 1] - 0.125 * (EC[:, 0] - EC[:, 2])
        w = (EC[:, 0] - EC[:, 2]) / (0.16 * L)
        Ls.append(L)
        ws.append(w)
    Ls, ws = np.concatenate(Ls), np.concatenate(ws)
    assert Ls.min() >= 0.45 - 1e-9 and Ls.max() <= 0.80 + 1e-9, (Ls.min(), Ls.max())
    assert ws.min() >= -0.15 - 1e-9 and ws.max() <= 1.0 + 1e-9, (ws.min(), ws.max())
    REPORT["palette_ranges"] = {"element_concrete_lightness": [float(Ls.min()), float(Ls.max())],
                                "element_concrete_warmth": [float(ws.min()), float(ws.max())]}


# ------------------------------------------------------------------------------------------------ runner
def main() -> int:
    if not __debug__:
        print("run without -O: the tests are plain asserts")
        return 1
    DEV.mkdir(parents=True, exist_ok=True)
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    failed = 0
    start = time.perf_counter()
    for name, fn in tests:
        t = time.perf_counter()
        try:
            fn()
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
        else:
            print(f"ok   {name} ({time.perf_counter() - t:.1f} s)")
    print(f"{len(tests) - failed} passed, {failed} failed, {time.perf_counter() - start:.1f} s")
    REPORT.update({"passed": len(tests) - failed, "failed": failed, "script_sha256": sha256_file(__file__),
                   "provenance": S.provenance()})
    write_atomic(DEV / "sim_render_test_report.json", json.dumps(REPORT, indent=1, default=float).encode())
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
