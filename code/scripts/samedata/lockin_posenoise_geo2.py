"""Unclipped window IoU of the pose-noise levels: the second reading of lock-in protocol v1, Section 5's 'share of
crops whose window IoU with the original is below 0.5' (companion of lockin_posenoise.py; written 20 Dec 2026 after
the review of that script, before any prediction or score of the analysis).

Why a companion: the sha256 of lockin_posenoise.py is recorded in every level's rows.json, so that script stays
unedited. This one imports it read-only and reads the rows.json files it wrote; nothing is re-cut and no frame or
image is read.

  PYTHONIOENCODING=utf-8 KMP_DUPLICATE_LIB_OK=TRUE python -B scripts/samedata/lockin_posenoise_geo2.py
  -> work/out/samedata/lockin/posenoise/geometry_s123_unclipped.json (CPU, about a second)

Rulings
  - Two readings of 'window IoU with the original' are reported side by side; neither replaces the other.
    clipped: the IoU of the two windows clipped to the frame, i.e. of the frame pixels the two crops hold. This is
      lockin_posenoise.py's ruling, fixed before any result, and its number in geometry_s123.json; it stays as written.
    unclipped: the IoU of the P0 windows as croprule.window_of gives them, the 'window' field of the test rows.json
      and of each level's rows.json. This is the literal reading and the one consistent with the precedent:
      scripts/cmp728/noise_sweep.py computes window_iou_with_k0 on the stored, unclipped windows (its crops were
      padded grey to the full window, so there the window as cut and the unclipped window are the same).
  - A crop whose element is behind the camera (status behind_camera) has no window: its unclipped IoU counts as 0, as
    its clipped IoU already does. A crop whose element is out of the frame (status out_of_frame) has a window: its
    stored unclipped IoU is used (its clipped IoU is 0 because no crop is cut).
  - Checks, each a refusal: every stored iou_unclipped equals lockin_posenoise.window_iou(window, window_original) to
    1e-12; every level holds the same crop codes; level 0 gives unclipped IoU 1 for every crop; the clipped share and
    count computed here equal geometry_s123.json's share_iou_below_0.5 and n for every level and subset when that
    file exists (it is then hashed into the output).
  - Subsets: all crops, the scored crops (last answer dokulmus, kalipta or filiz; lockin_posenoise.labels) and each
    storey. Per subset: share and count below 0.5 in both readings, the crops below 0.5 in one reading only, mean,
    median, 10th percentile and minimum of the unclipped IoU, and how many level-k and original windows reach beyond
    the frame (the source of the gap: clipping drops the off-frame part of both windows from the union).
  - The threshold is lockin_posenoise.IOU_BAR (0.5), strict 'below' as there.
Nothing is overwritten ('xb'); one LOG.md line after the full run.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import lockin_posenoise as P  # noqa: E402  (read-only; its sha256 is recorded in every rows.json)

OUT_NAME = "geometry_s123_unclipped.json"
MAIN_NAME = "geometry_s123.json"
TOL = 1e-12
LOG = True                                       # tests switch the LOG.md line off
STATUSES = ("ok",) + P.NO_CROP


def out_path() -> str:
    return os.path.join(P.OUT, OUT_NAME)


def beyond_frame(win, wh) -> bool:
    """True when a [x0, y0, x1, y1) window reaches outside the frame [0, W] x [0, H]."""
    if win is None:
        return False
    return bool(win[0] < 0 or win[1] < 0 or win[2] > wh[0] or win[3] > wh[1])


def unclipped_iou(row: dict) -> float:
    """The unclipped IoU of one level row: 0 for behind_camera (no window), else the stored value, which must equal
    the IoU recomputed from the row's two windows."""
    st, where = row["status"], f"{row['code']} level {row.get('level')}"
    if st not in STATUSES:
        raise SystemExit(f"{where}: unknown status {st!r}")
    if st == "behind_camera":
        if row.get("window") is not None or row.get("iou_unclipped") is not None:
            raise SystemExit(f"{where}: behind_camera with a window or an unclipped IoU")
        return 0.0
    if row.get("window") is None or row.get("iou_unclipped") is None:
        raise SystemExit(f"{where}: status {st} without a window or an unclipped IoU")
    v = float(row["iou_unclipped"])
    if abs(P.window_iou(row["window"], row["window_original"]) - v) > TOL:
        raise SystemExit(f"{where}: stored unclipped IoU differs from the recomputed one")
    return v


def summary(rows: list) -> dict:
    if not rows:
        return {"n": 0}
    bar = P.IOU_BAR
    u = np.array([unclipped_iou(r) for r in rows], float)
    c = np.array([float(r["iou_with_original"]) for r in rows], float)
    st = Counter(r["status"] for r in rows)
    return {"n": len(rows),
            "share_iou_unclipped_below_0.5": round(float((u < bar).mean()), 4),
            "n_iou_unclipped_below_0.5": int((u < bar).sum()),
            "share_iou_clipped_below_0.5": round(float((c < bar).mean()), 4),
            "n_iou_clipped_below_0.5": int((c < bar).sum()),
            "n_below_0.5_unclipped_only": int(((u < bar) & (c >= bar)).sum()),
            "n_below_0.5_clipped_only": int(((c < bar) & (u >= bar)).sum()),
            "iou_unclipped_mean": round(float(u.mean()), 4), "iou_unclipped_median": round(float(np.median(u)), 4),
            "iou_unclipped_p10": round(float(np.percentile(u, 10)), 4), "iou_unclipped_min": round(float(u.min()), 4),
            "iou_clipped_median": round(float(np.median(c)), 4),
            "windows_beyond_frame": sum(beyond_frame(r["window"], r["frame_wh"]) for r in rows),
            "original_windows_beyond_frame": sum(beyond_frame(r["window_original"], r["frame_wh"]) for r in rows),
            "status": {s: st.get(s, 0) for s in STATUSES}}


def subsets(rows: list, lab: dict) -> dict:
    return {"all": summary(rows), "scored": summary([r for r in rows if r["code"] in lab]),
            "per_storey": {t: summary([r for r in rows if r["test"] == t]) for t in P.TESTS}}


def check_levels(levels: dict) -> None:
    if sorted(levels) != list(range(len(P.LEVELS))):
        raise SystemExit(f"all {len(P.LEVELS)} levels must be cut (found {sorted(levels)})")
    codes0 = sorted(r["code"] for r in levels[0][0]["rows"])
    for k, (js, _) in levels.items():
        if sorted(r["code"] for r in js["rows"]) != codes0:
            raise SystemExit(f"level {k} holds other crop codes than level 0")
    bad = [r["code"] for r in levels[0][0]["rows"] if r["status"] != "ok" or unclipped_iou(r) != 1.0]
    if bad:
        raise SystemExit(f"level 0: {len(bad)} crops without unclipped IoU 1 ({bad[:5]})")


def check_main(geo: dict, main: dict) -> int:
    """Compare the clipped reading here with geometry_s123.json; refuse on any difference; return the comparisons."""
    n = 0
    for k, g in geo.items():
        m = main["geometry"].get(k)
        if m is None:
            raise SystemExit(f"{MAIN_NAME} has no level {k}")
        pairs = [(g["all"], m["all"]), (g["scored"], m["scored"])]
        pairs += [(g["per_storey"][t], m["per_storey"][t]) for t in P.TESTS]
        for a, b in pairs:
            if a["n"] != b["n"] or (a["n"] and a["share_iou_clipped_below_0.5"] != b["share_iou_below_0.5"]):
                raise SystemExit(f"level {k}: clipped share differs from {MAIN_NAME}")
            n += 1
    return n


def build() -> dict:
    levels = P.load_levels()
    check_levels(levels)
    lab = P.labels()
    geo = {str(k): {"sigma_t_m": P.LEVELS[k][0], "sigma_r_deg": P.LEVELS[k][1], **subsets(js["rows"], lab)}
           for k, (js, _) in sorted(levels.items())}
    main_file = os.path.join(P.OUT, MAIN_NAME)
    main_sha, compared = None, None
    if os.path.exists(main_file):
        compared = check_main(geo, P.load_json(main_file))
        main_sha = P.sha256_file(main_file)
    names = ["all", "scored"] + list(P.TESTS)

    def table(key: str) -> dict:
        return {s: [(g[s] if s in ("all", "scored") else g["per_storey"][s])[key] for g in geo.values()]
                for s in names}

    own = P.sha256_file(P.__file__)
    return {"format": "lockin-posenoise-geometry-unclipped/1", "protocol": P.PROTOCOL, "section": 5,
            "companion_of": "scripts/samedata/lockin_posenoise.py", "iou_bar": P.IOU_BAR, "scored_crops": len(lab),
            "readings": {
                "unclipped": "IoU of the P0 windows as croprule.window_of gives them (the rows.json 'window' field); "
                             "the literal reading, consistent with the precedent noise_sweep.window_iou_with_k0",
                "clipped": "IoU of the windows clipped to the frame (the pixels the crops hold); "
                           "lockin_posenoise.py's ruling and the number in geometry_s123.json"},
            "rules": {"behind_camera": "no window: unclipped IoU counted as 0 (clipped IoU is 0 too)",
                      "out_of_frame": "the stored unclipped IoU of its window (clipped IoU is 0: no crop is cut)"},
            "share_below_0.5_by_level": {"unclipped": table("share_iou_unclipped_below_0.5"),
                                         "clipped": table("share_iou_clipped_below_0.5")},
            "count_below_0.5_by_level": {"unclipped": table("n_iou_unclipped_below_0.5"),
                                         "clipped": table("n_iou_clipped_below_0.5")},
            "geometry": geo,
            "checks": {"stored_unclipped_equals_recomputed": "passed", "same_codes_all_levels": "passed",
                       "level0_unclipped_iou_all_1": "passed",
                       "clipped_equals_geometry_s123": "passed" if compared else "geometry_s123.json absent",
                       "subsets_compared_with_geometry_s123": compared,
                       "lockin_posenoise_unchanged_since_cut": all(js.get("code_sha256") == own
                                                                   for js, _ in levels.values())},
            "inputs": {"rows_sha256": {str(k): s for k, (_, s) in sorted(levels.items())},
                       "rows_code_sha256": {str(k): js.get("code_sha256") for k, (js, _) in sorted(levels.items())},
                       "geometry_s123_sha256": main_sha, "lockin_posenoise_sha256": own,
                       "code_sha256": P.sha256_file(os.path.abspath(__file__))}}


def log(text: str) -> None:
    if LOG and os.path.abspath(P.OUT) == os.path.abspath(os.path.join(P.LOCKIN, "posenoise")) and \
            os.path.abspath(P.LOCKIN) == os.path.abspath(os.path.join(P.REPO, "work", "out", "samedata", "lockin")):
        sys.path.insert(0, os.path.join(P.REPO, "scripts", "isaac"))
        import paths
        paths.log_line(text)


def cmd() -> str:
    name = out_path()
    if os.path.exists(name):
        raise SystemExit(f"{name} exists")
    res = build()
    P.write_new(name, res)
    u, c = res["share_below_0.5_by_level"]["unclipped"], res["share_below_0.5_by_level"]["clipped"]
    for k in range(len(P.LEVELS)):
        print(f"L{k}: IoU<0.5 unclipped {u['all'][k]:.4f} (scored {u['scored'][k]:.4f}), "
              f"clipped {c['all'][k]:.4f} (scored {c['scored'][k]:.4f})")
    log(f"samedata lockin posenoise geo2: unclipped window IoU < 0.5 per level (all crops) {u['all']}, clipped "
        f"{c['all']}; {name}")
    return name


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.parse_args(argv)
    cmd()
    return 0


if __name__ == "__main__":
    sys.exit(main())
