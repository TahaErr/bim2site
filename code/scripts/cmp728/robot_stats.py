"""robot_stats.py -- CMP 728: does the simulated robot obey its kinematic rules? (protocol D3, instructor feedback)

NEW file, written 2026-11-28 by the orchestrator. It reads the six real-floor tour trajectories that tours.py wrote
(work/out/cmp728/real/traj_<fc>_tour<k>.npz: t, x, y, psi, v, omega at dt = 0.05 s) and checks them, by finite
differences, against robot.py's limits: |v| <= V_MAX, |omega| <= W_MAX, |dv/dt| <= A_MAX, |domega/dt| <= ALPHA_MAX.
It also re-integrates the unicycle model from the logged commands (x' = v cos psi, y' = v sin psi, psi' = omega,
robot.step_unicycle) and reports the largest gap to the logged pose (the pose follows the model, not a learned or
scripted path), and the footprint clearance to the BIM obstacles (robot.OccupancyGrid.obstacle_distance, exact
below 0.5 m) at every logged step (collision = clearance < radius 0.30 m).
Output: work/out/cmp728/analysis/robot_stats.json
CLI: python -B scripts/cmp728/robot_stats.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import robot  # noqa: E402
import site_geom  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
REAL = os.path.join(ROOT, "work", "out", "cmp728", "real")
OUT = os.path.join(ROOT, "work", "out", "cmp728", "analysis")
FLOORS = {"1d": "Kat_1", "2d": "Kat_2"}
TOL = 1e-9


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {"limits": {"v_max": robot.V_MAX, "omega_max": robot.W_MAX, "a_max": robot.A_MAX,
                      "alpha_max": robot.ALPHA_MAX, "dt": robot.DT, "radius": robot.RADIUS},
           "tours": {}, "inputs_sha256": {}}
    grids = {}
    for fc, floor in FLOORS.items():
        grids[fc] = robot.OccupancyGrid(site_geom.obstacles(floor), site_geom.slab_outline(floor), res=robot.RES)
        for k in range(3):
            p = os.path.join(REAL, "traj_%s_tour%d.npz" % (fc, k))
            z = np.load(p, allow_pickle=False)
            res["inputs_sha256"][os.path.basename(p)] = sha(p)
            t, x, y, psi, v, w = (z[n].astype(float) for n in ("t", "x", "y", "psi", "v", "omega"))
            dt = np.diff(t)
            acc = np.diff(v) / dt
            alpha = np.diff(w) / dt
            # re-integrate the logged commands with the robot's own step function
            gap_xy, gap_psi = 0.0, 0.0
            for i in range(len(t) - 1):
                xn, yn, pn = robot.step_unicycle(x[i], y[i], psi[i], v[i + 1], w[i + 1], dt[i])
                gap_xy = max(gap_xy, float(np.hypot(xn - x[i + 1], yn - y[i + 1])))
                gap_psi = max(gap_psi, float(abs(robot.wrap(pn - psi[i + 1]))))
            gap_xy0, gap_psi0 = 0.0, 0.0
            for i in range(len(t) - 1):
                xn, yn, pn = robot.step_unicycle(x[i], y[i], psi[i], v[i], w[i], dt[i])
                gap_xy0 = max(gap_xy0, float(np.hypot(xn - x[i + 1], yn - y[i + 1])))
                gap_psi0 = max(gap_psi0, float(abs(robot.wrap(pn - psi[i + 1]))))
            # clearance at EVERY logged step (revised 2026-11-28 after the independent verification: a 0.25 s
            # sample understated the minimum by up to 6 mm)
            clr = np.array([grids[fc].obstacle_distance((x[i], y[i])) for i in range(len(t))])
            ds = np.hypot(np.diff(x), np.diff(y))
            res["tours"]["%s_tour%d" % (fc, k)] = {
                "steps": int(len(t)), "duration_s": float(t[-1] - t[0]), "path_m": float(ds.sum()),
                "dt_min": float(dt.min()), "dt_max": float(dt.max()),
                "max_abs_v": float(np.abs(v).max()), "max_abs_omega": float(np.abs(w).max()),
                "max_abs_dv_dt": float(np.abs(acc).max()), "max_abs_domega_dt": float(np.abs(alpha).max()),
                "violations": {
                    "v": int((np.abs(v) > robot.V_MAX + TOL).sum()),
                    "omega": int((np.abs(w) > robot.W_MAX + TOL).sum()),
                    "dv_dt": int((np.abs(acc) > robot.A_MAX + 1e-6).sum()),
                    "domega_dt": int((np.abs(alpha) > robot.ALPHA_MAX + 1e-6).sum())},
                "share_time_turning_in_place": float(np.mean((np.abs(v) < 1e-9) & (np.abs(w) > 1e-9))),
                "reintegration_gap_cmd_next": {"xy_m": gap_xy, "psi_rad": gap_psi},
                "reintegration_gap_cmd_same": {"xy_m": gap_xy0, "psi_rad": gap_psi0},
                "min_clearance_m": float(clr.min()), "argmin_step": int(clr.argmin()),
                "collisions": int((clr < robot.RADIUS).sum()),
            }
            print(fc, k, json.dumps(res["tours"]["%s_tour%d" % (fc, k)]))
    tt = res["tours"].values()
    res["all"] = {"path_m": sum(r["path_m"] for r in tt), "duration_s": sum(r["duration_s"] for r in tt),
                  "max_abs_v": max(r["max_abs_v"] for r in tt), "max_abs_omega": max(r["max_abs_omega"] for r in tt),
                  "max_abs_dv_dt": max(r["max_abs_dv_dt"] for r in tt),
                  "max_abs_domega_dt": max(r["max_abs_domega_dt"] for r in tt),
                  "violations": sum(sum(r["violations"].values()) for r in tt),
                  "min_clearance_m": min(r["min_clearance_m"] for r in tt),
                  "collisions": sum(r["collisions"] for r in tt)}
    res["script_sha256"] = sha(os.path.abspath(__file__))
    with open(os.path.join(OUT, "robot_stats.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("ALL", json.dumps(res["all"]))


if __name__ == "__main__":
    main()
