"""CMP 728: tests of real_frames.py (protocol D4, D5; CONTRACTS v2 'Real crops'). Numbers and hashes only: no image
is ever shown; decoded arrays are compared numerically.

  python -B scripts/cmp728/test_real_frames.py          # prints a JSON summary; exit code 1 if a check fails
  python -B scripts/cmp728/test_real_frames.py --full   # also reports zero-noise byte agreement on all 6,933 rows

Checks (sample: 300 views.json rows drawn without replacement with numpy default_rng(20261128), the simulator pose
seed of CONTRACTS, sorted by row index):
0. D5 gate on ALL rows (geometry only, ~2 s, no image read): the set of rows whose zero-noise window differs from
   the stored 'window' by more than 2 px must equal KNOWN_WINDOW_EXCEPTIONS (declared, see real_frames' docstring),
   and window_ok() must be False exactly for them;
1. sample, zero noise: recut window == stored 'window' within 2 px (max abs over the 4 numbers; rows in
   KNOWN_WINDOW_EXCEPTIONS are excluded here because check 0 covers them), left/right edges within 0.5 px (max abs
   over 24 points each);
2. share of zero-noise JPEGs whose sha1 == stored 'plain_sha1' (reported; expected ~100 % since croprule.cut and
   encode_jpeg are copies of w6_zoom.cut_fixed / enc and frames are decoded with cv2.imread as p0_pool did). Every
   mismatch is investigated numerically: the stored crop work/out/main_finding/views/img/<item>.jpg is decoded and
   compared with ours (mean abs difference, PSNR), and the frame is re-cut with the stored window to separate a
   geometry difference from a decode/resize/encode difference. Pass condition: every mismatch has a window
   difference (pure geometry) or the share is >= 99 %; and recut(use_stored_edges=True) is byte-identical on all;
3. noise: every sampled row re-projected with dx = +0.05 m and, separately, dy = +0.05 m. The observed shift of the
   window centre is compared with the pinhole shift of the element centre at mid height (z 1.70 m) predicted from the
   camera displacement (exact pinhole formula, no window rule). Pass, for each of dx and dy: median
   |observed - predicted| <= 1 px and 99th percentile <= 3 px (window corners are integers and the 3:4 window width
   changes in steps of 3 px, so ~1-2 px of rounding is expected), and no shift > fx * 0.05 / 1.0 m (~49 px: the 2 m
   minimum distance halves that). Also dpsi = 0.2 deg is reported (expected ~ fx * tan(0.2 deg) = 3.4 px);
4. sealed check: views.json overlaps the 103 sealed W6 test crops 0 times; recut and write_crops refuse a row whose
   (floor, frame, key) is sealed (a synthetic row built from one sealed key, the frame is never read); with
   RF.sealed_test_crops monkeypatched to add the plain_sha1 of an ordinary row, recut and write_crops refuse that
   row's bytes after encoding and write_crops writes nothing;
5. write_crops smoke test in work/out/cmp728/dev/real_frames_test/: 4 crops (one Kat_1 and one Kat_2 row, zero and
   noise), files hash to the manifest, a rerun is a no-op (also with noise -0.0), a conflicting rerun is refused,
   manifest columns are the contract's; the D5 gate refuses a KNOWN_WINDOW_EXCEPTIONS row; invalid tours (7, 1.9,
   True) are refused; provenance records script/input hashes and crop_ids per write; the flags sidecar has one row
   per manifest row with views.json's test_column;
6. caching: editing nested fields of a load_views() / view_by_item() row changes neither later projections nor later
   load_views() calls.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import croprule  # noqa: E402
import real_frames as RF  # noqa: E402

SEED = 20261128
N_SAMPLE = 300
DEV = os.path.join(RF.ROOT, "work", "out", "cmp728", "dev", "real_frames_test")
# Declared D5 exception (measured on all 6,933 rows, geometry only): the 3:4 size of this view sits exactly at a ceil
# boundary (k = 236.000 from the pose, 236.0045 from the stored edges), so its zero-noise window is one size step
# (4 px) off. write_crops refuses it; tours.py must pick another view (window_ok).
KNOWN_WINDOW_EXCEPTIONS = frozenset({"1d_C97_t0001.50"})


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)


def pinhole_u(row, dx, dy, dpsi_deg, z=1.70):
    """u of the element centre at height z from the cut pose + noise, plain pinhole (fx, cx of the map camera)."""
    _, cam, el = RF._floor_ctx(row["floor"])
    p = RF.cut_pose(row)
    R = croprule.cam_matrix(math.radians(p["heading_deg"] + dpsi_deg), math.radians(float(p["pitch_deg"])),
                            math.radians(float(p["roll_deg"])))
    C = np.array([p["x_m"] + dx, p["y_m"] + dy, float(row["pose"]["cam_h_m"])])
    X = np.r_[el[row["key"]]["center"], z]
    Xc = R @ (X - C)
    return cam.fx * Xc[0] / Xc[2] + cam.cx


def full_table(views):
    """Report only (not a pass criterion; --full, ~1 min): zero-noise byte agreement over every views.json row."""
    t0 = time.time()
    werr, sha_eq, big = [], 0, []
    cur, img = None, None
    for r in sorted(views, key=lambda r: (r["floor"], r["frame"])):
        if (r["floor"], r["frame"]) != cur:
            cur = (r["floor"], r["frame"])
            img = RF.read_frame(*cur)
        c = RF.recut(r, img=img)
        d = max(abs(a - b) for a, b in zip(c["window"], r["window"]))
        werr.append(d)
        sha_eq += c["sha1"] == r["plain_sha1"]
        if d > 2:
            big.append({"item": r["item"], "window": c["window"], "stored": r["window"]})
    werr = np.asarray(werr)
    return {"n": len(views), "sha1_equal": int(sha_eq), "sha1_share": sha_eq / len(views),
            "window_diff_counts": {str(k): int((werr == k).sum()) for k in np.unique(werr)},
            "rows_over_2px": big, "seconds": round(time.time() - t0, 1)}


def _refuses(exc, fn, *a, **kw) -> bool:
    try:
        fn(*a, **kw)
    except exc:
        return True
    return False


def _file_bytes(p):
    if not os.path.exists(p):
        return None
    with open(p, "rb") as f:
        return f.read()


def _sel(r, variant, tour, **noise):
    d = {"variant": variant, "floor_code": r["floor"], "tour": tour, "key": r["key"], "view_item": r["item"]}
    d.update(noise)
    return d


def main():
    import cv2
    t_all = time.time()
    res, ok = {}, {}
    views = RF.load_views()
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(views), N_SAMPLE, replace=False))
    sample = [views[i] for i in idx]
    res["sample"] = {"n": len(sample), "seed": SEED, "floors": {f: sum(r["floor"] == f for r in sample)
                                                                for f in RF.FLOOR_CODES},
                     "rows_total": len(views)}

    # 0. D5 gate over all rows (geometry only)
    t0 = time.time()
    werr_all = np.asarray([RF.window_error(r) for r in views])
    over = {views[i]["item"] for i in np.where(werr_all > RF.WINDOW_TOL_PX)[0]}
    not_ok = {r["item"] for r in views if not RF.window_ok(r["item"])}
    res["d5_gate_all_rows"] = {"n": len(views), "window_diff_counts": {str(int(k)): int((werr_all == k).sum())
                                                                       for k in np.unique(werr_all)},
                               "rows_over_2px": sorted(over), "declared": sorted(KNOWN_WINDOW_EXCEPTIONS),
                               "seconds": round(time.time() - t0, 1)}
    ok["d5_gate_all_rows_equals_declared"] = bool(over == KNOWN_WINDOW_EXCEPTIONS and not_ok == over)

    # 1-2. zero-noise recut agreement
    win_err, edge_err, sha_eq, stored_file_eq, stored_edges_eq, mism, exact_rows = [], [], 0, 0, 0, [], []
    t0 = time.time()
    for r in sample:
        img = RF.read_frame(r["floor"], r["frame"])
        c = RF.recut(r, img=img)
        win_err.append(max(abs(a - b) for a, b in zip(c["window"], r["window"])))
        edge_err.append(float(max(np.abs(c["left"] - np.asarray(r["left"])).max(),
                                  np.abs(c["right"] - np.asarray(r["right"])).max())))
        with open(r["img"], "rb") as f:
            stored = f.read()
        stored_file_eq += hashlib.sha1(stored).hexdigest() == r["plain_sha1"]
        stored_edges_eq += RF.recut(r, img=img, use_stored_edges=True)["sha1"] == r["plain_sha1"]
        if c["sha1"] == r["plain_sha1"]:
            sha_eq += 1
            exact_rows.append(r)
            continue
        st = cv2.imdecode(np.frombuffer(stored, np.uint8), cv2.IMREAD_COLOR)
        ours = cv2.imdecode(np.frombuffer(c["jpeg_bytes"], np.uint8), cv2.IMREAD_COLOR)
        cs, _, _ = croprule.cut(img, r["window"])
        same_win_sha = hashlib.sha1(croprule.encode_jpeg(cs, 90)).hexdigest() == r["plain_sha1"]
        mism.append({"item": r["item"], "window_diff_px": win_err[-1],
                     "mad_decoded": float(np.abs(st.astype(int) - ours.astype(int)).mean()),
                     "psnr_decoded_db": psnr(st, ours), "psnr_prejpeg_vs_stored_db": psnr(st, c["crop_bgr"]),
                     "stored_window_recut_sha1_equal": bool(same_win_sha)})
    t_recut = (time.time() - t0) / len(sample)
    win_err, edge_err = np.asarray(win_err), np.asarray(edge_err)
    in_exc = np.asarray([r["item"] in KNOWN_WINDOW_EXCEPTIONS for r in sample])
    res["zero_noise"] = {
        "window_max_abs_px": {"p50": float(np.median(win_err)), "max": float(win_err.max()),
                              "share_le_2px": float((win_err <= 2).mean()), "share_exact": float((win_err == 0).mean()),
                              "n_declared_exceptions_in_sample": int(in_exc.sum())},
        "edge_max_abs_px": {"p50": float(np.median(edge_err)), "p99": float(np.percentile(edge_err, 99)),
                            "max": float(edge_err.max()), "share_le_0.5px": float((edge_err <= 0.5).mean())},
        "sha1_equal_plain_sha1": {"n": sha_eq, "share": sha_eq / len(sample)},
        "stored_img_file_sha1_equal_plain_sha1": stored_file_eq,
        "use_stored_edges_sha1_equal_plain_sha1": stored_edges_eq, "mismatches": mism,
        "sec_per_recut_incl_decode": round(t_recut, 4)}
    ok["window_le_2px"] = bool((win_err[~in_exc] <= 2).all())
    ok["edges_le_0.5px"] = bool((edge_err <= 0.5).all())
    ok["sha1_share_or_explained"] = bool(sha_eq / len(sample) >= 0.99 or all(m["window_diff_px"] > 0 for m in mism))
    ok["stored_edges_byte_exact"] = stored_edges_eq == len(sample)

    # 3. noise sensitivity (geometry only)
    t0 = time.time()
    fx = RF._floor_ctx("1d")[1].fx
    rows = {"dx": [], "dy": [], "psi": []}
    for r in sample:
        w0 = RF.project(r)[2]
        c0 = 0.5 * (w0[0] + w0[2])
        u0 = pinhole_u(r, 0.0, 0.0, 0.0)
        for name, (dx, dy) in (("dx", (0.05, 0.0)), ("dy", (0.0, 0.05))):
            w1 = RF.project(r, dx=dx, dy=dy)[2]
            rows[name].append((0.5 * (w1[0] + w1[2]) - c0, pinhole_u(r, dx, dy, 0.0) - u0,
                               max(abs(a - b) for a, b in zip(w1, w0))))
        w2 = RF.project(r, dpsi_deg=0.2)[2]
        rows["psi"].append(0.5 * (w2[0] + w2[2]) - c0)
    t_proj = (time.time() - t0) / (4 * len(sample))
    for name in ("dx", "dy"):
        a = np.asarray(rows[name])
        err = np.abs(a[:, 0] - a[:, 1])
        res["noise_%s_0.05m" % name] = {
            "centre_shift_abs_px": {"p50": float(np.median(np.abs(a[:, 0]))),
                                    "p95": float(np.percentile(np.abs(a[:, 0]), 95)), "max": float(np.abs(a[:, 0]).max())},
            "pred_abs_px": {"p50": float(np.median(np.abs(a[:, 1]))), "max": float(np.abs(a[:, 1]).max())},
            "abs_err_vs_pinhole_px": {"p50": float(np.median(err)), "p99": float(np.percentile(err, 99)),
                                      "max": float(err.max())},
            "corr_obs_pred": float(np.corrcoef(a[:, 0], a[:, 1])[0, 1]),
            "window_max_abs_change_px": {"p50": float(np.median(a[:, 2])), "max": float(a[:, 2].max())}}
        ok["noise_%s_plausible" % name] = bool(np.median(err) <= 1.0 and np.percentile(err, 99) <= 3.0
                                               and np.abs(a[:, 0]).max() <= fx * 0.05 / 1.0)
    ps = np.asarray(rows["psi"])
    res["noise_dpsi_0.2deg"] = {"centre_shift_px": {"p50": float(np.median(ps)), "min": float(ps.min()),
                                                    "max": float(ps.max())},
                                "expected_px": fx * math.tan(math.radians(0.2))}
    res["sec_per_projection"] = round(t_proj, 5)

    # 4. sealed check (exact keys)
    n_overlap = RF.sealed_overlap_count(views)
    keys, sha1s = RF.sealed_test_crops()
    fk, frame, key = sorted(keys)[0]
    fake = {"floor": fk, "frame": frame, "key": key, "item": "sealed_probe"}
    refused = _refuses(SystemExit, RF.recut, fake)
    stored_sha_overlap = sum(r["plain_sha1"] in sha1s for r in views)
    res["sealed"] = {"n_sealed_keys": len(keys), "n_sealed_sha1": len(sha1s), "views_overlap_keys": n_overlap,
                     "views_overlap_plain_sha1": stored_sha_overlap, "recut_refuses_sealed_key": refused,
                     "views_near_sealed_within_1s": sum(RF.near_sealed(r) for r in views),
                     "views_test_column": sum(bool(r["test_column"]) for r in views)}
    ok["sealed"] = bool(n_overlap == 0 and stored_sha_overlap == 0 and refused and len(keys) == 103)

    # 5. write_crops smoke test (dev folder only)
    if os.path.isdir(DEV):
        shutil.rmtree(DEV)
    man_path = os.path.join(DEV, "crops_manifest.csv")
    sel_rows = [next(r for r in sample if r["floor"] == f) for f in RF.FLOOR_CODES]       # one Kat_1, one Kat_2
    zero = [_sel(r, "zero", 0, noise_dx=0.0, noise_dy=0.0, noise_dpsi_deg=0.0) for r in sel_rows]
    noise = [_sel(r, "noise", 1, dx=0.031, dy=-0.042, dpsi_deg=0.15) for r in sel_rows]
    w_zero = RF.write_crops(zero, "zero", out_root=DEV, source={"caller": "test_real_frames smoke"})
    w_noise = RF.write_crops(noise, "noise", out_root=DEV)
    w_again = RF.write_crops(zero, "zero", out_root=DEV)
    w_negzero = RF.write_crops([dict(z, noise_dx=-0.0, noise_dpsi_deg=-0.0) for z in zero], "zero", out_root=DEV)
    snap = _file_bytes(man_path)
    conflict = _refuses(ValueError, RF.write_crops, [dict(noise[0], dx=0.0, dy=0.0, dpsi_deg=0.0)], "noise",
                        out_root=DEV)
    # D5 gate: a declared exception is refused before anything is written
    exc_row = RF.view_by_item(sorted(KNOWN_WINDOW_EXCEPTIONS)[0])
    gate_refused = _refuses(ValueError, RF.write_crops, [_sel(exc_row, "zero", 0)], "zero", out_root=DEV)
    # tours outside (0, 1, 2) or non-integral
    tour_refused = {repr(t): _refuses(ValueError, RF.write_crops, [_sel(sel_rows[0], "zero", t)], "zero",
                                      out_root=DEV) for t in (7, 1.9, True, -1)}
    tour_accept = RF.crop_id("zero", "1d", "S9001", 1.0) == "zero_1d_S9001_tour1"
    # sealed key through write_crops (probe row added to the private index for this check only)
    index = RF._views_by_item()
    index["sealed_probe"] = fake
    try:
        sealed_ws = _refuses(SystemExit, RF.write_crops, [{"variant": "zero", "floor_code": fk, "tour": 0, "key": key,
                                                           "view_item": "sealed_probe"}], "zero", out_root=DEV)
    finally:
        del index["sealed_probe"]
    # sealed bytes after encoding: pretend an ordinary row's plain_sha1 is sealed
    probe = next(r for r in exact_rows if r["item"] not in {s["item"] for s in sel_rows})
    probe_path = os.path.join(DEV, "crops", "zero", RF.crop_id("zero", probe["floor"], probe["key"], 2) + ".jpg")
    real_sealed = RF.sealed_test_crops
    RF.sealed_test_crops = lambda: (keys, sha1s | {probe["plain_sha1"]})
    try:
        sha_recut = _refuses(SystemExit, RF.recut, probe)
        sha_ws = _refuses(SystemExit, RF.write_crops, [_sel(probe, "zero", 2)], "zero", out_root=DEV)
    finally:
        RF.sealed_test_crops = real_sealed
    nothing_written = _file_bytes(man_path) == snap and not os.path.exists(probe_path)

    with open(man_path, encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        cols, man = rd.fieldnames, list(rd)
    files_ok = all(RF.sha256_file(os.path.join(RF.ROOT, m["crop_path"])) == m["sha256"] for m in man)
    zero_matches_stored = all(hashlib.sha1(open(os.path.join(RF.ROOT, m["crop_path"]), "rb").read()).hexdigest()
                              == RF.view_by_item(m["view_item"])["plain_sha1"] for m in man if m["variant"] == "zero")
    shapes = [cv2.imdecode(np.fromfile(os.path.join(RF.ROOT, m["crop_path"]), np.uint8), cv2.IMREAD_COLOR).shape
              for m in man]
    with open(os.path.join(DEV, "crops_manifest.provenance.json"), encoding="utf-8") as f:
        prov = json.load(f)
    wr = prov["writes"]
    prov_ok = (len(wr) == 4 and all(w.get("script_sha256") and w.get("inputs_sha256") for w in wr)
               and sorted(sum((w["crop_ids_new"] for w in wr), [])) == sorted(m["crop_id"] for m in man)
               and wr[0]["source"] == {"caller": "test_real_frames smoke"} and len(wr[2]["crop_ids_reverified"]) == 2
               and wr[0]["script_sha256"].get("scripts/cmp728/real_frames.py") == RF.sha256_file(RF.__file__)
               and prov["manifest_sha256"] == RF.sha256_file(man_path))
    with open(os.path.join(DEV, "crops_flags.csv"), encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        fcols, flags = rd.fieldnames, list(rd)
    flags_ok = (fcols == RF.FLAG_COLUMNS and [g["crop_id"] for g in flags] == [m["crop_id"] for m in man]
                and all(int(g["test_column"]) == int(bool(RF.view_by_item(m["view_item"])["test_column"]))
                        for g, m in zip(flags, man)))
    res["write_crops"] = {"n_rows": len(man), "floors": sorted({m["floor"] for m in man}),
                          "new": [len(w_zero), len(w_noise), len(w_again), len(w_negzero)],
                          "columns_are_contract": cols == RF.MANIFEST_COLUMNS, "files_hash_to_manifest": files_ok,
                          "zero_variant_equals_stored_plain_sha1": zero_matches_stored,
                          "crop_shapes": sorted({str(s) for s in shapes}), "conflict_refused": conflict,
                          "d5_gate_refused": gate_refused, "tour_refused": tour_refused, "tour_1.0_accepted": tour_accept,
                          "sealed_selection_refused": sealed_ws, "sealed_sha1_recut_refused": sha_recut,
                          "sealed_sha1_write_refused": sha_ws, "refusals_wrote_nothing": nothing_written,
                          "provenance_per_write_ok": prov_ok, "flags_ok": flags_ok,
                          "flags": [{k: g[k] for k in ("crop_id", "test_column", "near_sealed")} for g in flags],
                          "crop_ids": [m["crop_id"] for m in man]}
    ok["write_crops"] = bool(len(man) == 4 and [len(w_zero), len(w_noise), len(w_again), len(w_negzero)] == [2, 2, 0, 0]
                             and {m["floor"] for m in man} == {"Kat_1", "Kat_2"}
                             and cols == RF.MANIFEST_COLUMNS and files_ok and zero_matches_stored and conflict
                             and gate_refused and all(tour_refused.values()) and tour_accept
                             and sealed_ws and sha_recut and sha_ws and nothing_written and prov_ok and flags_ok
                             and shapes == [(768, 576, 3)] * 4)

    # 6. caching: callers' edits do not reach the cache
    item = sample[0]["item"]
    before = RF.project(RF.view_by_item(item))[2]
    k = next(i for i, r in enumerate(RF.load_views()) if r["item"] == item)
    rows_edit = RF.load_views()
    rows_edit[k]["pose"]["cam_h_m"] = 2.0
    rows_edit[k]["window"][0] = -999
    vb = RF.view_by_item(item)
    vb["pose"]["x_m"] += 1.0
    vb["left"][0][0] = -1.0
    after = RF.project(RF.view_by_item(item))[2]
    fresh = RF.load_views()[k]
    res["cache_isolation"] = {"window_before": before, "window_after": after}
    ok["cache_isolation"] = bool(before == after and fresh["pose"]["cam_h_m"] == views[k]["pose"]["cam_h_m"]
                                 and fresh["window"] == views[k]["window"]
                                 and RF._views_by_item()[item]["left"][0][0] == views[k]["left"][0][0])

    if "--full" in sys.argv:
        res["full_table_report_only"] = full_table(views)

    res["checks"] = ok
    res["passed"] = all(ok.values())
    res["seconds_total"] = round(time.time() - t_all, 1)
    res["script_sha256"] = {RF.rel(p): RF.sha256_file(p) for p in (os.path.abspath(__file__),
                                                                   os.path.abspath(RF.__file__),
                                                                   os.path.abspath(croprule.__file__))}
    print(json.dumps(res, indent=1))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
