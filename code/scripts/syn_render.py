"""Exact-label synthetic renderer for a bare reinforced-concrete floor.

The scene is 2.5-D: every solid is a vertical prism standing on the slab
(columns and shear walls from the plan, downstand beams under the soffit,
floor clutter).  That means a per-image-column ray cast against the plan
footprints solves visibility EXACTLY -- no z-buffer approximation and no
painter's-algorithm ordering error -- because along one image column the
depth order of the prisms is the same for every pixel.

Boxes are read off an instance-id buffer produced by the same ray cast, so
a label is by construction the visible extent of that column, occlusion
included.  Nothing is hand-tuned to make the labels agree with the picture;
they are the same computation.

Camera convention matches src/siteloc/render.py and the registered
trajectory: forward = (cos yaw, sin yaw) in drawing metres, +v is down.
"""
from __future__ import annotations

import numpy as np
import cv2

CEIL_H = 3.7
CAM_H = 1.60
REAL_W, REAL_FOCAL = 1920.0, 976.9        # work/intrinsics.json


class RCfg:
    def __init__(self, width=1280, height=720):
        self.width = int(width)
        self.height = int(height)
        self.focal = REAL_FOCAL * self.width / REAL_W
        self.cx = self.width / 2.0
        self.cy = self.height / 2.0


# ---------------------------------------------------------------- geometry
def rect_poly(a, b, w):
    """Rectangle of width w centred on the segment a->b."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = b - a
    n = np.linalg.norm(d)
    if n < 1e-9:
        return None
    d = d / n
    p = np.array([-d[1], d[0]]) * (w / 2.0)
    return np.array([a - p, b - p, b + p, a + p])


def beam_pairs(plan, max_span=9.0, band=0.9, min_span=1.2):
    """Nearest-neighbour column pairs along x and along y.

    A Turkish RC frame has downstand beams spanning column to column; they
    are the most conspicuous thing in the real photographs after the columns
    themselves, and the detector has to learn they are NOT columns.
    """
    C = plan.centers
    pairs = []
    for i in range(len(C)):
        for axis in (0, 1):
            other = 1 - axis
            best, bd = None, 1e9
            for j in range(len(C)):
                if j == i:
                    continue
                d = C[j] - C[i]
                if abs(d[other]) > band or d[axis] <= 0:
                    continue
                if not (min_span < d[axis] < max_span):
                    continue
                if d[axis] < bd:
                    bd, best = d[axis], j
            if best is not None:
                pairs.append((i, best))
    return sorted(set(pairs))


def make_objects(plan, pairs, rng, beams=True, clutter=0, cam_xy=None):
    """Prisms for one scene: (poly, z0, z1, label) with label>=0 for columns."""
    objs = []
    for i, col in enumerate(plan.columns):
        objs.append((np.asarray(col.corners, float), 0.0, CEIL_H, i))
    if beams:
        bw = float(rng.uniform(0.22, 0.40))
        bd = float(rng.uniform(0.35, 0.75))
        C = plan.centers
        for i, j in pairs:
            p = rect_poly(C[i], C[j], bw)
            if p is not None:
                objs.append((p, CEIL_H - bd, CEIL_H, -1))
    for _ in range(clutter):
        if cam_xy is None:
            break
        for _try in range(12):
            ang = rng.uniform(-np.pi, np.pi)
            rad = rng.uniform(1.5, 18.0)
            c = np.asarray(cam_xy) + rad * np.array([np.cos(ang), np.sin(ang)])
            if not plan.contains(c) or plan.inside_any_column(c, 0.3):
                continue
            if rng.random() < 0.22:                    # tall thin prop / pipe
                sz = np.array([rng.uniform(0.05, 0.18), rng.uniform(0.05, 0.18)])
                z1 = rng.uniform(1.0, 2.6)
            else:                                      # pallet / bag / board
                sz = np.array([rng.uniform(0.3, 1.6), rng.uniform(0.3, 1.6)])
                z1 = rng.uniform(0.08, 1.1)
            th = rng.uniform(0, np.pi)
            hw, hh = sz / 2
            loc = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            objs.append((loc @ R.T + c, 0.0, float(z1), -1))
            break
    return objs


def _segments(polys):
    seg, owner = [], []
    for k, p in enumerate(polys):
        n = len(p)
        for i in range(n):
            a, b = p[i], p[(i + 1) % n]
            seg.append([a[0], a[1], b[0], b[1]])
            owner.append(k)
    return np.array(seg, float), np.array(owner, int)


def _ray_hits(O, D, seg):
    """t (W,S) along each ray to each segment; inf where no forward hit."""
    A = seg[:, 0:2]
    E = seg[:, 2:4] - seg[:, 0:2]
    den = D[:, None, 0] * E[None, :, 1] - D[:, None, 1] * E[None, :, 0]
    bad = np.abs(den) < 1e-12
    den = np.where(bad, 1.0, den)
    b = A[None, :, :] - O[None, None, :]
    t = (b[..., 0] * E[None, :, 1] - b[..., 1] * E[None, :, 0]) / den
    s = (b[..., 0] * D[:, None, 1] - b[..., 1] * D[:, None, 0]) / den
    ok = (~bad) & (t > 1e-6) & (s >= -1e-9) & (s <= 1 + 1e-9)
    return np.where(ok, t, np.inf)


# ---------------------------------------------------------------- backgrounds
def procedural_background(h, w, rng):
    """A fully synthetic 'outside': sky gradient, blocks, ground, noise.

    Deliberately NOT photographic crops of the site.  The synthetic set must
    contain zero real pixels from Kat_1, otherwise a good transfer number
    could be explained by leakage rather than by the geometry.
    """
    sky_top = np.array([rng.uniform(150, 255), rng.uniform(150, 255),
                        rng.uniform(140, 250)])
    sky_bot = np.clip(sky_top + rng.uniform(-60, 60, 3), 60, 255)
    g = np.linspace(0, 1, h)[:, None, None]
    img = (sky_top[None, None, :] * (1 - g) + sky_bot[None, None, :] * g)
    img = np.repeat(img, w, axis=1).astype(np.float32)
    hz = int(h * rng.uniform(0.35, 0.72))
    style = rng.integers(0, 3)
    if style == 0:                       # skyline of slabs with window grids
        x = 0
        while x < w:
            bw = int(rng.uniform(0.06, 0.28) * w)
            bh = int(rng.uniform(0.15, 0.85) * hz)
            col = rng.uniform(60, 230, 3)
            cv2.rectangle(img, (x, hz - bh), (x + bw, hz), col.tolist(), -1)
            if rng.random() < 0.8:
                wc = np.clip(col + rng.uniform(-90, 90, 3), 0, 255)
                sx = max(6, int(bw / rng.integers(3, 9)))
                sy = max(6, int(bh / rng.integers(3, 12)))
                for yy in range(hz - bh + sy // 2, hz - sy, sy):
                    for xx in range(x + sx // 2, x + bw - sx // 2, sx):
                        cv2.rectangle(img, (xx, yy),
                                      (xx + sx // 2, yy + sy // 2),
                                      wc.tolist(), -1)
            x += bw + int(rng.uniform(0, 0.03 * w))
    elif style == 1:                     # random polygon soup
        for _ in range(rng.integers(6, 22)):
            p = rng.integers(0, [w, h], (rng.integers(3, 6), 2))
            cv2.fillPoly(img, [p.astype(np.int32)], rng.uniform(30, 255, 3).tolist())
    # ground strip
    gc = rng.uniform(70, 200, 3)
    cv2.rectangle(img, (0, hz), (w, h), gc.tolist(), -1)
    for _ in range(rng.integers(0, 40)):
        cx, cy = rng.integers(0, w), rng.integers(hz, h)
        cv2.circle(img, (int(cx), int(cy)), int(rng.uniform(3, 40)),
                   np.clip(gc + rng.uniform(-70, 70, 3), 0, 255).tolist(), -1)
    n = rng.normal(0, rng.uniform(2, 22), (h, w, 1)).astype(np.float32)
    img = img + n
    k = int(rng.integers(0, 4)) * 2 + 1
    if k > 1:
        img = cv2.GaussianBlur(img, (k, k), 0)
    return np.clip(img, 0, 255).astype(np.uint8)


def plain_background(h, w):
    img = np.full((h, w, 3), 245, np.uint8)
    return img


# ---------------------------------------------------------------- the render
def render_scene(plan, pose, objs, cfg, rng=None, plain=False):
    """Render one pose. Returns (bgr uint8, idbuf int16, info dict)."""
    x, y, yaw = pose
    W, H = cfg.width, cfg.height
    f = cfg.focal
    cx = cfg.cx
    cam_h = CAM_H
    pitch = roll = 0.0
    if not plain:
        cam_h = CAM_H + float(rng.normal(0, 0.07))
        pitch = float(np.clip(rng.normal(0, np.radians(2.6)), -np.radians(8),
                              np.radians(8)))
        roll = float(np.clip(rng.normal(0, np.radians(1.8)), -np.radians(6),
                             np.radians(6)))
    cy = cfg.cy + f * np.tan(pitch)

    u = np.arange(W, dtype=np.float64) + 0.5
    alpha = np.arctan2(u - cx, f)
    cosa = np.cos(alpha)
    beta = yaw - alpha
    D = np.stack([np.cos(beta), np.sin(beta)], 1)
    O = np.array([x, y], float)

    polys = [o[0] for o in objs]
    z0 = np.array([o[1] for o in objs])
    z1 = np.array([o[2] for o in objs])
    lab = np.array([o[3] for o in objs], np.int32)
    nobj = len(objs)

    seg, owner = _segments(polys)
    t = _ray_hits(O, D, seg).reshape(W, nobj, 4)    # every prism is a 4-gon
    r_obj = t.min(axis=2)
    face = t.argmin(axis=2)

    # slab edge: the camera is inside the outline, so exactly one forward hit
    oseg, _ = _segments([np.asarray(plan.outline, float)])
    r_out = _ray_hits(O, D, oseg).min(axis=1)
    r_out = np.where(np.isfinite(r_out), r_out, 60.0)

    # ---- appearance parameters
    if plain:
        tint = np.ones(3)
        base = np.full((nobj, 8), 0.80)
        floor_v, ceil_v = 0.72, 0.86
        fog_d, haze = 1e6, 235.0
        img = plain_background(H, W).astype(np.float32)
    else:
        tint = np.clip(1.0 + rng.normal(0, 0.045, 3), 0.8, 1.2)
        gmean = rng.uniform(0.55, 0.92)
        base = np.clip(gmean + rng.normal(0, rng.uniform(0.02, 0.10),
                                          (nobj, 8)), 0.12, 1.0)
        if rng.random() < 0.65:                     # directional light
            L = rng.uniform(-np.pi, np.pi)
            Lv = np.array([np.cos(L), np.sin(L)])
            amb = rng.uniform(0.45, 0.8)
            for k in range(nobj):
                p = polys[k]
                for i in range(len(p)):
                    a, b = p[i], p[(i + 1) % len(p)]
                    e = b - a
                    nn = np.array([e[1], -e[0]])
                    nn = nn / max(np.linalg.norm(nn), 1e-9)
                    base[k, i] *= amb + (1 - amb) * max(0.0, float(nn @ Lv))
        floor_v = rng.uniform(0.55, 0.92)
        ceil_v = rng.uniform(0.50, 0.95)
        fog_d = rng.uniform(12.0, 200.0)
        haze = rng.uniform(140, 255)
        img = procedural_background(H, W, rng).astype(np.float32)

    for k in range(nobj):
        if lab[k] < 0 and z1[k] < CEIL_H - 1e-6 and not plain:
            base[k] *= rng.uniform(0.35, 1.15)      # clutter: any brightness

    vg = (np.arange(H, dtype=np.float64) + 0.5)[:, None]

    def shade(vals, r):
        w_ = 1.0 - np.exp(-np.asarray(r) / fog_d)
        return np.clip(255.0 * vals * (1 - w_) + haze * w_, 0, 255)

    # ---- ceiling soffit and floor slab, out to the slab edge
    denom_c = np.maximum(vg - cy, 1e-9)
    r_floor = f * cam_h / (denom_c * cosa[None, :])
    m_floor = (vg > cy) & (r_floor <= r_out[None, :])
    denom_u = np.maximum(cy - vg, 1e-9)
    r_ceil = f * (CEIL_H - cam_h) / (denom_u * cosa[None, :])
    m_ceil = (vg < cy) & (r_ceil <= r_out[None, :])
    fl = shade(floor_v, np.clip(r_floor, 0, 200))
    ce = shade(ceil_v, np.clip(r_ceil, 0, 200))
    img = np.where(m_floor[..., None], fl[..., None] * tint[None, None, :], img)
    img = np.where(m_ceil[..., None], ce[..., None] * tint[None, None, :], img)

    # ---- prisms, per image-column far to near (exact for 2.5-D scenes)
    K = min(8, nobj)
    order = np.argsort(r_obj, axis=1)[:, :K]
    idb = np.full((H, W), -1, np.int16)
    for k in range(K - 1, -1, -1):
        o = order[:, k]
        r = r_obj[np.arange(W), o]
        good = np.isfinite(r)
        if not good.any():
            continue
        rr = np.where(good, r, 1e9)
        vtop = cy + f * (cam_h - z1[o]) / (rr * cosa)
        vbot = cy + f * (cam_h - z0[o]) / (rr * cosa)
        fc = face[np.arange(W), o]
        col = shade(base[o, fc], rr)
        colr = np.clip(col[:, None] * tint[None, :], 0, 255)
        m = good[None, :] & (vg >= vtop[None, :]) & (vg <= vbot[None, :])
        img = np.where(m[..., None], colr[None, :, :], img)
        idb = np.where(m, np.where(good, lab[o], -1)[None, :].astype(np.int16),
                       idb)

    img = np.clip(img, 0, 255).astype(np.uint8)

    # ---- roll, then everything downstream reads the SAME id buffer
    if abs(roll) > 1e-4:
        M = cv2.getRotationMatrix2D((W / 2, H / 2), np.degrees(roll), 1.0)
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        idb = cv2.warpAffine(idb.astype(np.float32), M, (W, H),
                             flags=cv2.INTER_NEAREST,
                             borderValue=-1).astype(np.int16)

    info = {"cam_h": cam_h, "pitch": pitch, "roll": roll}
    return img, idb, info


# ---------------------------------------------------------------- photometry
def photometric(img, rng):
    """Exposure, blur, noise, JPEG.  Applied after the id buffer is fixed."""
    x = img.astype(np.float32)
    gam = rng.uniform(0.55, 1.5)
    x = 255.0 * np.power(np.clip(x / 255.0, 0, 1), gam)
    x = (x - 128.0) * rng.uniform(0.7, 1.35) + 128.0 + rng.uniform(-35, 45)
    if rng.random() < 0.25:                                   # vignette
        h, w = x.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        rr = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        x *= (1 - rng.uniform(0.15, 0.5) * np.clip(rr, 0, 1.4)[..., None] ** 2)
    x = np.clip(x, 0, 255)
    p = rng.random()
    if p < 0.45:
        k = int(rng.integers(1, 5)) * 2 + 1
        x = cv2.GaussianBlur(x, (k, k), 0)
    elif p < 0.6:                                             # motion blur
        L = int(rng.integers(5, 19))
        ker = np.zeros((L, L), np.float32)
        ang = rng.uniform(0, np.pi)
        cv2.line(ker, (int(L / 2 - np.cos(ang) * L / 2), int(L / 2 - np.sin(ang) * L / 2)),
                 (int(L / 2 + np.cos(ang) * L / 2), int(L / 2 + np.sin(ang) * L / 2)),
                 1, 1)
        ker /= max(ker.sum(), 1)
        x = cv2.filter2D(x, -1, ker)
    x = x + rng.normal(0, rng.uniform(0.5, 9.0), x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- labels
def boxes_from_idbuf(idb, min_w=10, min_h=28, min_px=350, min_fill=0.30):
    """Visible bounding box of every column instance in the id buffer."""
    out = []
    ids = np.unique(idb)
    for i in ids:
        if i < 0:
            continue
        m = idb == i
        n = int(m.sum())
        if n < min_px:
            continue
        ys, xs = np.nonzero(m)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        w, h = x1 - x0, y1 - y0
        if w < min_w or h < min_h:
            continue
        if n / float(w * h) < min_fill:      # split by an occluder: drop it
            continue
        out.append((int(i), x0, y0, x1, y1))
    return out
