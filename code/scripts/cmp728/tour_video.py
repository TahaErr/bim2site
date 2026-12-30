"""tour_video.py -- CMP 728: a plan-view video of one robot tour in the BIM (presentation material, synthetic only).

NEW file, written 2026-11-28 by the orchestrator. It draws only BIM geometry and the logged robot state, never an
image of the site: the occupancy grid of the floor (robot.OccupancyGrid from site_geom), the 51 element footprints,
the robot disk (radius 0.30 m) with its heading and the camera's horizontal field of view (half angle 44.5 deg, the
tours' value), the driven trail, and a status line with t, v and omega against their limits.
Input: work/out/cmp728/real/traj_<fc>_tour<k>.npz (tours.py). Output: work/out/cmp728/analysis/tour_<fc>_tour<k>.mp4
(ffmpeg, H.264, 20 fps; SPEEDUP x real time).
CLI: python -B scripts/cmp728/tour_video.py [--floor 1d] [--tour 0] [--speedup 20]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import robot  # noqa: E402
import site_geom  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
REAL = os.path.join(ROOT, "work", "out", "cmp728", "real")
OUT = os.path.join(ROOT, "work", "out", "cmp728", "analysis")
FLOORS = {"1d": "Kat_1", "2d": "Kat_2"}
HALF_FOV = np.radians(44.5)
FPS = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor", default="1d", choices=list(FLOORS))
    ap.add_argument("--tour", type=int, default=0)
    ap.add_argument("--speedup", type=float, default=20.0)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Circle, Polygon, Wedge

    floor = FLOORS[a.floor]
    grid = robot.OccupancyGrid(site_geom.obstacles(floor), site_geom.slab_outline(floor), res=robot.RES)
    z = np.load(os.path.join(REAL, "traj_%s_tour%d.npz" % (a.floor, a.tour)), allow_pickle=False)
    t, x, y, psi, v, w = (z[n].astype(float) for n in ("t", "x", "y", "psi", "v", "omega"))
    img = np.zeros(grid.shape, np.uint8)
    img[~grid.plan_free] = 1
    img[grid.occ] = 2
    ext = [grid.origin[0], grid.origin[0] + grid.shape[1] * grid.res,
           grid.origin[1], grid.origin[1] + grid.shape[0] * grid.res]
    fig, ax = plt.subplots(figsize=(12.8, 6.4), dpi=100)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.92, bottom=0.06)
    ax.imshow(img, origin="lower", extent=ext, cmap=ListedColormap(["#ffffff", "#f4e6c8", "#4a4a4a"]),
              vmin=0, vmax=2, interpolation="nearest")
    for key, e in site_geom.elements().items():
        ax.add_patch(Polygon(np.asarray(e["corners"]), closed=True, fc="#1a9850", ec="k", lw=0.4, zorder=3))
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    trail, = ax.plot([], [], "-", color="#2166ac", lw=1.2, zorder=4)
    body = Circle((x[0], y[0]), robot.RADIUS, fc="#d6604d", ec="k", lw=0.8, zorder=6)
    ax.add_patch(body)
    fov = Wedge((x[0], y[0]), 3.5, 0, 1, fc="#fdae61", alpha=0.35, ec="none", zorder=5)
    ax.add_patch(fov)
    head, = ax.plot([], [], "-", color="k", lw=1.5, zorder=7)
    title = ax.set_title("", fontsize=11, family="monospace")
    step = max(1, int(round(a.speedup / FPS / robot.DT)))
    idx = np.arange(0, len(t), step)
    tmp = tempfile.mkdtemp(prefix="tourvid_", dir=os.path.join(ROOT, "work", "out", "cmp728", "dev"))
    try:
        for n, i in enumerate(idx):
            trail.set_data(x[: i + 1], y[: i + 1])
            body.center = (x[i], y[i])
            fov.set_center((x[i], y[i]))
            fov.set_theta1(np.degrees(psi[i] - HALF_FOV))
            fov.set_theta2(np.degrees(psi[i] + HALF_FOV))
            head.set_data([x[i], x[i] + 0.45 * np.cos(psi[i])], [y[i], y[i] + 0.45 * np.sin(psi[i])])
            title.set_text("%s tour %d (BIM plan, model-based motion)   t = %6.1f s   v = %.2f / %.1f m/s   "
                           "omega = %+.2f / %.1f rad/s   x%.0f" % (floor, a.tour, t[i] - t[0], v[i], robot.V_MAX,
                                                                  w[i], robot.W_MAX, a.speedup))
            fig.savefig(os.path.join(tmp, "f%05d.png" % n))
        os.makedirs(OUT, exist_ok=True)
        dest = os.path.join(OUT, "tour_%s_tour%d.mp4" % (a.floor, a.tour))
        ff = shutil.which("ffmpeg")
        if not ff:
            raise SystemExit("ffmpeg not found")
        subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", os.path.join(tmp, "f%05d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                        dest + ".tmp.mp4"], check=True)
        os.replace(dest + ".tmp.mp4", dest)
        print("wrote", os.path.relpath(dest, ROOT), len(idx), "frames")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
