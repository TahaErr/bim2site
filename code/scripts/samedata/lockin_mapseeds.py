"""Two seeds of one K2A map compared (night 20 Dec 2026): frames each seed holds, a similarity alignment of the
second seed's camera centres onto the first's over the frames both hold (Umeyama), the position and rotation
residuals after it in metres (map units times the registration's scale), and each seed's tears (2 s spans over 3x
the median span, the rule of the map step) with their start times. Reads only the seeds' export/sfm.json
and one registration JSON; writes one JSON under work/out/samedata/lockin/ (never overwritten).

  python -B scripts/samedata/lockin_mapseeds.py --clip S2K3v18 --seeds 0,1 --reg-tag col_loose --out mapseeds_S2K3v18
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LOC = os.path.join(ROOT, "work", "out", "samedata", "realtest", "loc")
OUT = os.path.join(ROOT, "work", "out", "samedata", "lockin")
SPAN_S, TEAR = 2.0, 3.0                                       # as in the map step


def tsec(name: str) -> float:
    return float(re.search(r"_t(\d+(?:\.\d+)?)s", name).group(1))


def load(path: str) -> dict:
    d = json.load(open(path, encoding="utf-8"))
    return {"n_frames": d.get("n_frames"), "poses": {p["name"]: (np.array(p["R_cw"], float),
                                                                 np.array(p["center"], float)) for p in d["poses"]}}


def umeyama(src: np.ndarray, dst: np.ndarray):
    """s, R, t with dst ~ s R src + t (least squares)."""
    ms, md = src.mean(0), dst.mean(0)
    xs, xd = src - ms, dst - md
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / (xs ** 2).sum(1).mean())
    return s, R, md - s * R @ ms


def _stats(v) -> dict:
    v = np.asarray(v, float)
    return {"median": round(float(np.median(v)), 4), "p90": round(float(np.percentile(v, 90)), 4),
            "max": round(float(v.max()), 4)}


def compare(path_a: str, path_b: str, metres_per_unit: float) -> dict:
    A, B = load(path_a), load(path_b)
    common = sorted(set(A["poses"]) & set(B["poses"]))
    if len(common) < 3:
        raise SystemExit(f"only {len(common)} common frames")
    ca = np.array([A["poses"][n][1] for n in common])
    cb = np.array([B["poses"][n][1] for n in common])
    s, R, t = umeyama(cb, ca)
    pos = np.linalg.norm(ca - (s * (R @ cb.T).T + t), axis=1) * metres_per_unit
    ang = []
    for n in common:
        Rwa = A["poses"][n][0].T
        Rwb = R @ B["poses"][n][0].T
        c = (np.trace(Rwa.T @ Rwb) - 1) / 2
        ang.append(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
    return {"registered_a": len(A["poses"]), "registered_b": len(B["poses"]), "common": len(common),
            "only_a": len(set(A["poses"]) - set(B["poses"])), "only_b": len(set(B["poses"]) - set(A["poses"])),
            "scale_b_to_a": round(s, 8), "metres_per_unit": metres_per_unit,
            "position_m": _stats(pos), "rotation_deg": _stats(ang),
            "share_position_over_0_5_m": round(float((pos > 0.5).mean()), 4)}


def tears(path: str) -> dict:
    P = load(path)["poses"]
    names = sorted(P, key=tsec)
    t = np.array([tsec(n) for n in names])
    C = np.array([P[n][1] for n in names])
    d, start, j = [], [], 0
    for i in range(len(names)):
        while j < len(names) - 1 and t[j] < t[i] + SPAN_S:
            j += 1
        if abs(t[j] - t[i] - SPAN_S) < 0.2:
            d.append(np.linalg.norm(C[j] - C[i]))
            start.append(t[i])
    r = np.array(d) / np.median(d)
    over = np.flatnonzero(r > TEAR)
    return {"registered": len(names), "spans": len(r), "over_3x": int(len(over)),
            "p99": round(float(np.percentile(r, 99)), 2), "max": round(float(r.max()), 2),
            "tear_start_s": [round(float(start[k]), 2) for k in over],
            "tear_ratio": [round(float(r[k]), 2) for k in over]}


def write_once(path: str, obj: dict) -> None:
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "xb") as fh:
        fh.write((json.dumps(obj, indent=1) + "\n").encode("utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clip", required=True)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--plan", default="A_Level4")
    ap.add_argument("--reg-tag", default="col_loose", help="registration whose scale turns map units into metres")
    ap.add_argument("--out", required=True, help="output stem under work/out/samedata/lockin/")
    a = ap.parse_args(argv)
    sa, sb = (int(x) for x in a.seeds.split(","))
    exp = lambda s: os.path.join(LOC, "sfm", a.clip, "k2a", f"seed{s}", "export", "sfm.json")  # noqa: E731
    reg_path = os.path.join(LOC, "out", f"reg_{a.clip}__{a.plan}_{a.reg_tag}.json")
    scale = float(json.load(open(reg_path, encoding="utf-8"))["scale"])
    res = {"format": "lockin-mapseeds/1", "clip": a.clip, "seeds": [sa, sb], "registration": os.path.relpath(
        reg_path, ROOT).replace(os.sep, "/"), "metres_per_unit": scale,
        "seed_a": tears(exp(sa)), "seed_b": tears(exp(sb)), "comparison": compare(exp(sa), exp(sb), scale)}
    out = os.path.join(OUT, a.out + ".json")
    write_once(out, res)
    c = res["comparison"]
    print(f"{a.clip} seeds {sa},{sb}: {c['registered_a']} / {c['registered_b']} frames, {c['common']} common; "
          f"position median {c['position_m']['median']} m p90 {c['position_m']['p90']} m, rotation median "
          f"{c['rotation_deg']['median']} deg; tears {res['seed_a']['over_3x']} / {res['seed_b']['over_3x']}; {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
