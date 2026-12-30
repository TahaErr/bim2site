"""CMP 728: the shared crop rule for simulator and real crops (the PhD's frozen P0/W6 rule).

One module, used by both sim_render.py and real_frames.py, so that simulator and real crops get the same framing.
Re-implemented from scripts/w6_zoom.py (item_box, natural_window, fixed_window, cut_fixed; P margins), from
scripts/acc3_edge.py (silhouette_corners, the OPENCV projection) and from scripts/verify_attitude.py (cam_matrix).
Those files are frozen PhD code with heavy imports, so the ~80 lines are copied here and not imported. The
validation in check_against_views() (CLI: python -B scripts/cmp728/croprule.py check) reproduces the stored
views.json windows of the PhD's P0 route from the R0 poses.

Conventions (CONTRACTS.md): plan metres, z above the walking surface; yaw counter-clockwise from +x; +pitch = nose
down; camera rows right, down, forward; pixel u right, v down.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

Z_LEVELS = np.linspace(0.20, 3.20, 12)          # P0 / F1 v2: silhouette samples above the walking surface
MARGIN_W, MARGIN_W_MIN = 1.0, 48.0              # w6_zoom P: margin_w, margin_w_min_px
MARGIN_V, MARGIN_V_MIN = 0.08, 48.0             # w6_zoom P: margin_v, margin_v_min_px
ASPECT = (3, 4)                                 # P0 chose 3:4 (width:height)
OUT_WH = (576, 768)                             # P0 output size
GREY = (128, 128, 128)
FRAME_W, FRAME_H = 1920, 1080


def cam_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """World-to-camera rotation (rows right, down, forward). Radians; +pitch looks down. verify_attitude.cam_matrix."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    fwd = np.array([cy * np.cos(pitch), sy * np.cos(pitch), -np.sin(pitch)])
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    n = np.linalg.norm(right)
    right = right / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])
    down = np.cross(fwd, right)
    cr, sr = np.cos(roll), np.sin(roll)
    return np.stack([cr * right + sr * down, -sr * right + cr * down, fwd])


class Camera:
    """Pinhole camera with optional OPENCV distortion (k1, k2, p1, p2), as acc3_edge.Cam."""

    def __init__(self, fx=976.9, fy=976.9, cx=960.0, cy=540.0, k1=0.0, k2=0.0, p1=0.0, p2=0.0,
                 width=FRAME_W, height=FRAME_H):
        self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)
        self.k1, self.k2, self.p1, self.p2 = float(k1), float(k2), float(p1), float(p2)
        self.width, self.height = int(width), int(height)

    @classmethod
    def from_sfm(cls, cam: dict) -> "Camera":
        if cam["model"] != "OPENCV":
            raise ValueError("OPENCV cameras only, got %s" % cam["model"])
        p = [float(x) for x in cam["params"][:8]]
        return cls(*p, width=cam["width"], height=cam["height"])

    def project(self, Xc: np.ndarray) -> np.ndarray:
        """Camera coordinates (N, 3) -> pixels (N, 2). OPENCV model within 1.5x the normalised radius of the image
        corners, pinhole beyond (acc3_blind.View.project: the polynomial folds back far outside the image)."""
        x, y = Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]
        r2 = x * x + y * y
        rad = 1 + self.k1 * r2 + self.k2 * r2 * r2
        xd = x * rad + 2 * self.p1 * x * y + self.p2 * (r2 + 2 * x * x)
        yd = y * rad + self.p1 * (r2 + 2 * y * y) + 2 * self.p2 * x * y
        uv = np.stack([self.fx * xd + self.cx, self.fy * yd + self.cy], 1)
        rl = 1.5 * max(math.hypot((u - self.cx) / self.fx, (v - self.cy) / self.fy)
                       for u in (0, self.width) for v in (0, self.height))
        far = r2 > rl * rl
        if far.any():
            uv[far] = np.c_[self.fx * x[far] + self.cx, self.fy * y[far] + self.cy]
        return uv


def silhouette_corners(p_cam_xy, corners, center) -> tuple[int, int]:
    """Indices (left, right) of the footprint corners with extreme bearings, as acc3_edge.silhouette_corners."""
    K = np.asarray(corners, float)
    dc = np.asarray(center, float) - np.asarray(p_cam_xy, float)
    dq = K - np.asarray(p_cam_xy, float)
    ang = np.arctan2(dc[0] * dq[:, 1] - dc[1] * dq[:, 0], dq @ dc)
    return int(np.argmax(ang)), int(np.argmin(ang))


def silhouette_points(corners, center, cam_xyz, R_wc, cam: Camera, z_levels=Z_LEVELS):
    """Left and right silhouette edges (12 x 2 each) of a footprint prism; None if any sample is behind the camera."""
    iL, iR = silhouette_corners(cam_xyz[:2], corners, center)
    out = []
    for i in (iL, iR):
        X = np.column_stack([np.repeat(np.asarray(corners, float)[i][None], len(z_levels), 0), z_levels])
        Xc = (X - np.asarray(cam_xyz, float)) @ R_wc.T
        if (Xc[:, 2] <= 0.05).any():
            return None
        out.append(cam.project(Xc))
    return out[0], out[1]


def item_box(L, R):
    L, R = np.asarray(L, float), np.asarray(R, float)
    allp = np.vstack([L, R])
    m = len(L) // 2
    return (float(allp[:, 0].min()), float(allp[:, 1].min()), float(allp[:, 0].max()), float(allp[:, 1].max()),
            float(np.linalg.norm(R[m] - L[m])))


def natural_window(L, R, W_=FRAME_W, H_=FRAME_H):
    x0, y0, x1, y1, wm = item_box(L, R)
    mx = max(MARGIN_W * wm, MARGIN_W_MIN)
    yc0, yc1 = max(y0, 0.0), min(y1, H_ - 1.0)
    hc = max(yc1 - yc0, 1.0)
    my = max(MARGIN_V * hc, MARGIN_V_MIN)
    top, bot = max(yc0 - my, 0.0), min(yc1 + my, float(H_))
    return {"box": [x0, y0, x1, y1], "w_mid": wm, "cx": 0.5 * (x0 + x1), "nat_w": (x1 - x0) + 2 * mx,
            "nat_top": top, "nat_bot": bot, "nat_h": bot - top}


def fixed_window(nw, ab=ASPECT, W_=FRAME_W, H_=FRAME_H):
    a_, b_ = ab
    k = int(math.ceil(max(nw["nat_w"] / a_, nw["nat_h"] / b_)))
    Wc, Hc = a_ * k, b_ * k
    x0 = int(round(nw["cx"] - Wc / 2.0))
    cy = 0.5 * (nw["nat_top"] + nw["nat_bot"])
    y0 = int(round(cy - Hc / 2.0))
    if Hc <= H_:
        y0 = min(max(y0, 0), H_ - Hc)
    else:
        y0 = min(max(y0, H_ - Hc), 0)
    return [x0, y0, x0 + Wc, y0 + Hc]


def window_of(L, R, W_=FRAME_W, H_=FRAME_H):
    """The P0 crop window [x0, y0, x1, y1) of a column from its silhouette edges."""
    return fixed_window(natural_window(L, R, W_, H_), ASPECT, W_, H_)


def cut(img, win, out_wh=OUT_WH, grey=GREY):
    """Cut a window (grey outside the frame) and resize isotropically to out_wh. Returns (crop, scale, grey_share)."""
    import cv2
    H_, W_ = img.shape[:2]
    x0, y0, x1, y1 = win
    Wc, Hc = x1 - x0, y1 - y0
    canvas = np.empty((Hc, Wc, 3), np.uint8)
    canvas[:] = np.array(grey, np.uint8)
    ix0, iy0, ix1, iy1 = max(x0, 0), max(y0, 0), min(x1, W_), min(y1, H_)
    if ix1 > ix0 and iy1 > iy0:
        canvas[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = img[iy0:iy1, ix0:ix1]
    inside = (max(ix1 - ix0, 0) * max(iy1 - iy0, 0)) / float(Wc * Hc)
    s = out_wh[0] / float(Wc)
    interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(canvas, tuple(out_wh), interpolation=interp), s, 1.0 - inside


def encode_jpeg(img_bgr, q=90) -> bytes:
    import cv2
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(q)])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


# ---------------------------------------------------------------------------------------------- validation

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
POSES = {"1d": "work/out/q7/acc3/register/K2A_1d_gate_a/k13_all/R0/poses.csv",
         "2d": "work/out/q7/acc3/register/K2A_2d_gate_a/k13_all/R0/poses.csv"}
SFM = {"1d": "work/sfm/K2A_1d_gate_a/sfm.json", "2d": "work/sfm/K2A_2d_gate_a/sfm.json"}
SHEET = "work/out/q7/k2acc/register/sheet_k13.json"
VIEWS = "work/out/main_finding/views/views.json"


def load_r0_poses(floor_code: str) -> dict:
    import csv
    out = {}
    with open(os.path.join(ROOT, POSES[floor_code]), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["frame"]] = r
    return out


def load_camera(floor_code: str) -> Camera:
    import json
    s = json.load(open(os.path.join(ROOT, SFM[floor_code]), encoding="utf-8"))
    cams = s["cameras"]
    if len(cams) != 1:
        raise ValueError("expected one camera in %s" % SFM[floor_code])
    return Camera.from_sfm(next(iter(cams.values())))


def load_elements() -> dict:
    """{key: {'cid', 'ci', 'center', 'corners'}} for the 51 sheet_k13 targets (K13_1 dropped), PhD col_keys rule."""
    import json
    from collections import Counter
    cols = json.load(open(os.path.join(ROOT, SHEET), encoding="utf-8"))["columns"]
    n = Counter(c["cid"] for c in cols)
    out = {}
    for i, c in enumerate(cols):
        key = c["cid"] if n[c["cid"]] == 1 else "%s@%d" % (c["cid"], i)
        if c["cid"] == "K13_1":
            continue
        out[key] = {"cid": c["cid"], "ci": i, "center": np.asarray(c["center"], float),
                    "corners": np.asarray(c["corners"], float)}
    return out


def project_view(row: dict, poses: dict, cam: Camera, elements: dict, dxy=(0.0, 0.0), dpsi_deg=0.0):
    """Silhouette edges and window of one views.json row from its frame's R0 pose (optionally perturbed)."""
    p = poses[row["frame"]]
    yaw = math.radians(float(p["heading_deg"]) + dpsi_deg)
    R = cam_matrix(yaw, math.radians(float(p["pitch_deg"])), math.radians(float(p["roll_deg"])))
    C = np.array([float(p["x_m"]) + dxy[0], float(p["y_m"]) + dxy[1], float(row["pose"]["cam_h_m"])])
    el = elements[row["key"]]
    sp = silhouette_points(el["corners"], el["center"], C, R, cam)
    if sp is None:
        return None
    L, Rr = sp
    return L, Rr, window_of(L, Rr, cam.width, cam.height)


def check_against_views(max_rows=None):
    """Reproduce the stored P0 windows and edges from the R0 poses. Prints and returns agreement statistics."""
    import json
    v = json.load(open(os.path.join(ROOT, VIEWS), encoding="utf-8"))["views"]
    if max_rows:
        v = v[:max_rows]
    elements = load_elements()
    poses = {f: load_r0_poses(f) for f in ("1d", "2d")}
    cams = {f: load_camera(f) for f in ("1d", "2d")}
    win_err, edge_err, missing = [], [], 0
    for r in v:
        f = r["floor"]
        if r["frame"] not in poses[f] or r["key"] not in elements:
            missing += 1
            continue
        res = project_view(r, poses[f], cams[f], elements)
        if res is None:
            missing += 1
            continue
        L, Rr, win = res
        win_err.append(max(abs(a - b) for a, b in zip(win, r["window"])))
        e = max(np.abs(L - np.asarray(r["left"])).max(), np.abs(Rr - np.asarray(r["right"])).max())
        edge_err.append(float(e))
    win_err, edge_err = np.asarray(win_err), np.asarray(edge_err)
    res = {"rows": len(v), "compared": int(len(win_err)), "missing": missing,
           "window_max_abs_px": {"p50": float(np.median(win_err)), "p99": float(np.percentile(win_err, 99)),
                                 "max": float(win_err.max()), "share_le_2px": float((win_err <= 2).mean())},
           "edge_max_abs_px": {"p50": float(np.median(edge_err)), "p99": float(np.percentile(edge_err, 99)),
                               "max": float(edge_err.max())}}
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        check_against_views(int(sys.argv[2]) if len(sys.argv) > 2 else None)
