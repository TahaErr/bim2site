"""Pure-PyTorch forward renderer for 3D Gaussian splatting scenes exported by Brush v0.3.0 (standard 3DGS PLY).

No custom CUDA kernels and nothing to compile: a tile-based rasteriser built from batched tensor ops (GPU or CPU).

API
  load_ply(src, device="cpu") -> scene dict of tensors (src: a path, or the PLY file as bytes)
      means (N,3) world (= COLMAP sparse/0) frame | scales (N,3) = exp(scale_*) | log_scales (N,3)
      rotations (N,4) unit quaternions (w, x, y, z) | opacities (N,) = sigmoid(opacity) | opacity_logits (N,)
      sh (N,16,3) SH coefficients, sh[:, 0] = f_dc, sh[:, 1 + k, c] = f_rest_{c * n_rest_per_channel + k}
      sh_degree int | n int | comments [str] | vertical_axis str or None
  to_device(scene, device) -> the same scene with its tensors on `device`
  render(scene, R_wc, t, fx, fy, cx, cy, width, height, window=None, out_size=None, bg=(0, 0, 0), ...)
      -> (H, W, 3) float32 tensor in [0, 1] on the scene's device, or a dict {"image", "alpha", "depth"} when
         return_alpha / return_depth is set (alpha = 1 - final transmittance, depth = alpha-normalised camera z).
      R_wc (3x3) and t (3,) map world to camera as in COLMAP (x_cam = R_wc @ x_world + t; COLMAP's qvec gives R_wc
      and tvec gives t); fx, fy, cx, cy, width, height describe the full frame. window = [x0, y0, x1, y1) in full-frame
      pixels (may reach outside the frame), rendered directly at out_size = (w, h) (default: the window's own size);
      window=None with out_size renders the whole frame at that size (e.g. Brush's eval resolution).
  read_colmap_cameras(path) / read_colmap_images(path) / read_colmap_points3d(path) / qvec_to_rotmat(q)
  psnr(a, b) | to_uint8(image) | frame_evidence(scene, points3d_path) | validate(data_dir, step) | bench(...)
CLI
  python -B scripts/cmp728/gs_render.py validate [--data work/out/cmp728/twin/smoke_1d] [--step 2000] [--json OUT]
  python -B scripts/cmp728/gs_render.py frame [--data ...]          # PLY frame vs COLMAP points3D evidence
  python -B scripts/cmp728/gs_render.py bench [--data ...] [--replicate 10] [--repeats 3]

Forward model (3DGS / gsplat conventions; the Evidence section gives the number that checks each against Brush)
  - Frame: the PLY coordinates are the COLMAP world frame of the training set's sparse/0 (identity map; the header's
    'Vertical axis: y' is only a viewer hint). Quaternions are (w, x, y, z) = rot_0..rot_3, normalised.
  - Covariance Sigma = R(q) diag(s)^2 R(q)^T; EWA projection Sigma2d = J W Sigma W^T J^T with the perspective
    Jacobian J at the camera-space mean, x/z and y/z clamped to the frame edges plus 0.3 half fields of view (1.3x
    the field of view for a centred principal point; jac_margin). The limits always come from the FULL frame, so a
    window render equals the crop of a full render (also inside the frame when the window reaches outside it).
    Then the 0.3 px^2 low-pass dilation Sigma2d += 0.3 I in output pixels, no opacity compensation (antialiased=False).
    Gaussians with camera z <= near = 0.01 are dropped.
  - Colour: real SH up to degree 3 (3DGS constants and basis) with d = normalise(mean - camera centre), plus 0.5,
    clamped at 0 (not at 1); the composited image is clamped to [0, 1]. Colours are display (sRGB) values: no gamma.
  - alpha = min(alpha_max, opacity * exp(-0.5 d^T Sigma2d^-1 d)) at pixel centres (i + 0.5, j + 0.5); contributions
    with alpha < 1/255 are skipped; front-to-back compositing in camera-z order; a pixel stops at the first Gaussian
    that would take its transmittance to <= 1e-4 (that Gaussian is not composited); C = sum c_i alpha_i T_i +
    T_final * bg, bg black as in Brush's eval renders. alpha_max = 0.99 (3DGS; gsplat uses 0.999; not identifiable
    from the smoke model, see Evidence).
  - Tiles of 16x16 px. Each Gaussian goes to the tiles its exact alpha >= 1/255 bounding box touches (half-widths
    sqrt(2 ln(255 opacity) Sigma2d_xx) and sqrt(2 ln(255 opacity) Sigma2d_yy), at most 3.33 sigma), so no
    contribution above the alpha threshold is cut. Per-tile lists (stable sort of (tile, depth rank)) are composited
    in chunks: alpha for (tiles, 256 px, K Gaussians) from one small matmul of the quadratic form in tile-centred
    coordinates, transmittance by a cumulative product, colour, weight and depth by a batched matmul; tiles retire when
    their list ends or all their pixels stopped. float32 throughout (TF32 matmuls are switched off while rendering).

Evidence (smoke set work/out/cmp728/twin/smoke_1d: Brush v0.3.0, 2000 steps, 323,472 Gaussians, 13 eval cameras;
numbers only, no image was looked at; scratch scripts and JSON results in work/out/cmp728/dev/gs/)
  - Brush's eval PNGs are 960x540 RGB: Brush's eval resolution (--max-resolution 960 halves 1920x1080), not a
    side-by-side (that would be 1920x540) and not a ground-truth copy (12.0-24.9 dB against the downscaled frames).
  - Frame (CLI 'frame'): nearest-neighbour distance from 20k Gaussian means to the 200k points3D Brush initialised
    them on, under the 48 signed axis permutations: identity median 7.5 mm (60 % within 1 cm); next best, x flipped,
    75.5 mm (3.9 %); y and z flipped 87.1 mm (1.5 %). Rendering the Gaussians in the y,z-flipped frame: 14.8 dB.
  - Validation (validate(): render at the PNG size, compare): PSNR 58.90-58.93 dB per image, mean 58.92 dB, which is
    the ceiling set by 8-bit rounding alone (10 log10(12 * 255^2) = 58.92 dB); the mean absolute difference is
    0.250/255, the mean rounding error; after rounding our render to uint8 the PSNR is 80.1-91.1 dB (mean 86.6):
    nearly every 8-bit value is identical.
  - One convention changed at a time (mean PSNR over the 13 images, against 58.92 dB): quaternion read (x, y, z, w)
    26.4 | f_rest coefficient-major 34.3 | f_rest by file position instead of name 34.4 | SH degree 0 / 1 / 2:
    34.5 / 37.2 / 41.6 | white background 22.1 | no dilation 45.6, 0.1 px^2 49.6 | opacity compensation 46.1 |
    pixel centres shifted half a pixel 41.4 | no 1/255 threshold 40.8 | no Jacobian clamp 16.0, clamp at the frame
    edge 38.9 | near 0.2 (3DGS) 33.3, and with uint8 rounding near 0.005 / 0.01 / 0.02 give 80.1 / 86.6 / 76.3 dB |
    SH colours clamped to [0, 1] instead of at 0 only 36.8 (5 % of the Gaussians have a channel > 1) | no early stop
    58.92 dB but 78.6 dB after rounding | alpha_max 0.999: identical (1 Gaussian of 323,472 has opacity > 0.99,
    max 0.9918). Not separately tested: z (not distance) as the sort key, and skipping (not compositing) the Gaussian
    that crosses the 1e-4 transmittance; both follow 3DGS / gsplat, and the 86.6 dB agreement leaves little room for
    a difference there.
  - Timing on the RTX 5080 (torch 2.11; the first render of a process takes 0.46-0.64 s: CUDA start-up), 4 cameras:
    323k Gaussians: 1920x1080 0.17 s mean (max 0.20 s), 576x768 window 0.04 s (max 0.06 s) whether it covers
    576x768, 810x1080 or 288x384 full-frame px, 960x540 eval views 30-70 ms. 3.2M Gaussians (10 jittered copies,
    scales / 10^(1/3)): 1920x1080 0.37 s (max 0.44 s), window 0.08-0.10 s (max 0.15 s); unshrunk copies (21M
    tile pairs): 1920x1080 max 0.46 s, window max 0.10 s; peak GPU memory 3.0 GB.
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import io
import json
import math
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396)
SH_C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658,
         1.445305721320277, -0.5900435899266435)

TILE = 16
DEFAULT_DATA = Path(__file__).resolve().parents[2] / "work" / "out" / "cmp728" / "twin" / "smoke_1d"

_PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
              "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
              "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


# ----------------------------------------------------------------------------------------------------------- PLY

def _parse_header(f):
    first = f.readline().strip()
    if first != b"ply":
        raise ValueError("not a PLY file")
    fmt, comments, elements = None, [], []
    while True:
        line = f.readline()
        if not line:
            raise ValueError("PLY header has no end_header")
        s = line.decode("ascii", "replace").strip()
        tok = s.split()
        if not tok:
            continue
        if tok[0] == "end_header":
            break
        if tok[0] == "format":
            fmt = tok[1]
        elif tok[0] == "comment":
            comments.append(s[len("comment"):].strip())
        elif tok[0] == "element":
            elements.append((tok[1], int(tok[2]), []))
        elif tok[0] == "property":
            if tok[1] == "list":
                raise ValueError("list properties are not supported")
            if not elements:
                raise ValueError("property before any element")
            elements[-1][2].append((tok[2], tok[1]))
    if fmt not in ("binary_little_endian", "binary_big_endian"):
        raise ValueError(f"unsupported PLY format {fmt!r} (binary PLY expected)")
    return fmt, comments, elements


def load_ply(src, device="cpu") -> dict:
    """Read a standard 3DGS / Brush PLY. Fields are mapped by NAME (Brush lists them in sorted-name order)."""
    f = io.BytesIO(bytes(src)) if isinstance(src, (bytes, bytearray, memoryview)) else open(src, "rb")
    with f:
        fmt, comments, elements = _parse_header(f)
        raw = f.read()
    endian = "<" if fmt == "binary_little_endian" else ">"
    vert, off = None, 0
    for name, count, props in elements:
        dt = np.dtype([(p, endian + _PLY_TYPES[t]) for p, t in props])
        if name == "vertex":
            if off + count * dt.itemsize > len(raw):
                raise ValueError("PLY vertex data is truncated")
            vert = np.frombuffer(raw, dtype=dt, count=count, offset=off)
            break
        off += count * dt.itemsize
    if vert is None:
        raise ValueError("PLY has no vertex element")
    names = set(vert.dtype.names)
    need = {"x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
            "rot_0", "rot_1", "rot_2", "rot_3"}
    if need - names:
        raise ValueError(f"PLY lacks 3DGS fields: {sorted(need - names)}")
    n = len(vert)

    def col(k):
        return np.asarray(vert[k], dtype=np.float32)

    rest_idx = sorted(int(m.group(1)) for k in names if (m := re.fullmatch(r"f_rest_(\d+)", k)))
    n_rest = len(rest_idx)
    if rest_idx != list(range(n_rest)) or n_rest % 3:
        raise ValueError(f"f_rest_* fields are not 0..3k-1 (found {n_rest})")
    per_ch = n_rest // 3                                 # SH coefficients beyond DC, per channel
    deg = int(round(math.sqrt(per_ch + 1))) - 1
    if (deg + 1) ** 2 != per_ch + 1 or deg > 3:
        raise ValueError(f"{n_rest} f_rest fields do not form SH degree 0..3")
    for c in comments:
        m = re.fullmatch(r"SH degree:\s*(\d+)", c)
        if m and int(m.group(1)) != deg:
            raise ValueError(f"header says SH degree {m.group(1)} but the fields give {deg}")
    sh = np.zeros((n, 16, 3), np.float32)
    sh[:, 0] = np.stack([col(f"f_dc_{i}") for i in range(3)], 1)
    if per_ch:
        # standard 3DGS layout: f_rest = features_rest (N, 3, per_ch) flattened channel-major
        rest = np.stack([col(f"f_rest_{i}") for i in range(n_rest)], 1).reshape(n, 3, per_ch)
        sh[:, 1:1 + per_ch] = rest.transpose(0, 2, 1)
    means = np.stack([col("x"), col("y"), col("z")], 1)  # = COLMAP world frame of sparse/0 (identity, see docstring)
    log_scales = np.stack([col(f"scale_{i}") for i in range(3)], 1)
    q = np.stack([col(f"rot_{i}") for i in range(4)], 1).astype(np.float64)   # (w, x, y, z), 3DGS / Brush order
    logit = col("opacity").astype(np.float64)
    # Like Brush's project_forward (|q|^2 < 1e-6 dropped; NaN sigma never drawn): a Gaussian with any non-finite field
    # or a degenerate quaternion gets zero opacity and neutral finite values, so it can never poison a tile.
    # (Orchestrator fix after the independent review, 2026-11-28.)
    bad = (~np.isfinite(means).all(1) | ~np.isfinite(log_scales).all(1) | ~np.isfinite(q).all(1)
           | ((q * q).sum(1) < 1e-6) | ~np.isfinite(logit) | ~np.isfinite(sh).all((1, 2)))
    if bad.any():
        means[bad] = 0.0
        log_scales[bad] = -10.0
        q[bad] = [1.0, 0.0, 0.0, 0.0]
        logit[bad] = -1e4
        sh[bad] = 0.0
    qn = np.linalg.norm(q, axis=1, keepdims=True)
    q = q / qn
    vaxis = next((m.group(1) for c in comments if (m := re.fullmatch(r"Vertical axis:\s*(\S+)", c))), None)
    t = lambda a: torch.from_numpy(np.array(a, dtype=np.float32, order="C")).to(device)   # own, writable copy
    return {"means": t(means), "log_scales": t(log_scales), "scales": t(np.exp(log_scales)),
            "rotations": t(q), "opacity_logits": t(logit), "opacities": t(1.0 / (1.0 + np.exp(-logit.astype(np.float64)))),
            "sh": t(sh), "sh_degree": deg, "n": n, "comments": comments, "vertical_axis": vaxis,
            "n_dropped_nonfinite": int(bad.sum())}


def to_device(scene: dict, device) -> dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in scene.items()}


# ------------------------------------------------------------------------------------------------------ COLMAP

def qvec_to_rotmat(q) -> np.ndarray:
    """COLMAP quaternion (w, x, y, z) -> 3x3 rotation matrix (world-to-camera for images.txt rows)."""
    w, x, y, z = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def read_colmap_cameras(path) -> dict:
    """cameras.txt -> {camera_id: dict(model, width, height, fx, fy, cx, cy)} (PINHOLE / SIMPLE_PINHOLE)."""
    cams = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        s = line.split()
        model, w, h, p = s[1], int(s[2]), int(s[3]), list(map(float, s[4:]))
        if model == "PINHOLE":
            fx, fy, cx, cy = p[:4]
        elif model == "SIMPLE_PINHOLE":
            fx, cx, cy = p[:3]
            fy = fx
        else:
            raise ValueError(f"camera model {model} is not a pinhole model")
        cams[int(s[0])] = {"model": model, "width": w, "height": h, "fx": fx, "fy": fy, "cx": cx, "cy": cy}
    return cams


def read_colmap_images(path) -> list:
    """images.txt -> [dict(image_id, name, qvec, tvec, R (world-to-camera), camera_id)] in file order."""
    out = []
    lines = [l for l in Path(path).read_text().splitlines() if not l.startswith("#")]
    i = 0
    while i < len(lines):
        s = lines[i].split()
        if len(s) >= 10:
            q = np.array(list(map(float, s[1:5])))
            out.append({"image_id": int(s[0]), "name": " ".join(s[9:]), "qvec": q,
                        "tvec": np.array(list(map(float, s[5:8]))), "R": qvec_to_rotmat(q), "camera_id": int(s[8])})
            i += 2                                       # the next line holds the 2D points
        else:
            i += 1
    return out


def read_colmap_points3d(path) -> np.ndarray:
    pts = []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            s = line.split(maxsplit=4)
            pts.append((float(s[1]), float(s[2]), float(s[3])))
    return np.asarray(pts, np.float64)


# ------------------------------------------------------------------------------------------------------ render

def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """(..., 4) unit quaternions (w, x, y, z) -> (..., 3, 3)."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def eval_sh(deg: int, sh: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Real SH (3DGS basis) of degree <= 3: sh (N, >=(deg+1)^2, 3), unit directions d (N, 3) -> (N, 3)."""
    res = SH_C0 * sh[:, 0]
    if deg > 0:
        x, y, z = d[:, 0:1], d[:, 1:2], d[:, 2:3]
        res = res - SH_C1 * y * sh[:, 1] + SH_C1 * z * sh[:, 2] - SH_C1 * x * sh[:, 3]
        if deg > 1:
            xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
            res = (res + SH_C2[0] * xy * sh[:, 4] + SH_C2[1] * yz * sh[:, 5] + SH_C2[2] * (2 * zz - xx - yy) * sh[:, 6]
                   + SH_C2[3] * xz * sh[:, 7] + SH_C2[4] * (xx - yy) * sh[:, 8])
            if deg > 2:
                res = (res + SH_C3[0] * y * (3 * xx - yy) * sh[:, 9] + SH_C3[1] * xy * z * sh[:, 10]
                       + SH_C3[2] * y * (4 * zz - xx - yy) * sh[:, 11]
                       + SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[:, 12]
                       + SH_C3[4] * x * (4 * zz - xx - yy) * sh[:, 13] + SH_C3[5] * z * (xx - yy) * sh[:, 14]
                       + SH_C3[6] * x * (xx - 3 * yy) * sh[:, 15])
    return res


@contextmanager
def _ieee_matmul():
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


def _np64(x, shape):
    if torch.is_tensor(x):
        x = x.detach().cpu().double().numpy()
    return np.asarray(x, np.float64).reshape(shape)


def _tensor(x, dev, shape):
    return torch.tensor(_np64(x, shape), dtype=torch.float32, device=dev)


@torch.no_grad()
def render(scene: dict, R_wc, t, fx: float, fy: float, cx: float, cy: float, width: int, height: int,
           window=None, out_size=None, bg=(0.0, 0.0, 0.0), *, sh_degree: int | None = None, near: float = 0.01,
           far: float = 1e10, alpha_max: float = 0.999, alpha_min: float = 1.0 / 255.0, t_min: float = 1e-4,
           blur: float = 0.3, antialiased: bool = False, jac_margin: float | None = 0.3, return_alpha: bool = False,
           return_depth: bool = False, chunk_budget: int | None = None, stats: dict | None = None):
    """Render the scene seen by the COLMAP camera (R_wc, t) (see the module docstring).

    sh_degree caps the SH degree used; jac_margin is the Jacobian clamp margin in half fields of view (None: no clamp);
    chunk_budget caps the (tile x pixel x Gaussian) elements per compositing step (memory); `stats`, if a dict,
    receives counts and timings."""
    with _ieee_matmul():
        return _render(scene, R_wc, t, float(fx), float(fy), float(cx), float(cy), int(width), int(height), window,
                       out_size, bg, sh_degree, near, far, alpha_max, alpha_min, t_min, blur, antialiased, jac_margin,
                       return_alpha, return_depth, chunk_budget, stats)


def _render(scene, R_wc, t, fx, fy, cx, cy, width, height, window, out_size, bg, sh_degree, near, far, alpha_max,
            alpha_min, t_min, blur, antialiased, jac_margin, return_alpha, return_depth, chunk_budget, stats):
    dev = scene["means"].device
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
    t0 = time.perf_counter()
    x0, y0, x1, y1 = (0.0, 0.0, float(width), float(height)) if window is None else map(float, window)
    if not (x1 > x0 and y1 > y0):
        raise ValueError(f"empty window {window}")
    ow, oh = (int(round(x1 - x0)), int(round(y1 - y0))) if out_size is None else (int(out_size[0]), int(out_size[1]))
    sx, sy = ow / (x1 - x0), oh / (y1 - y0)
    fxo, fyo, cxo, cyo = fx * sx, fy * sy, (cx - x0) * sx, (cy - y0) * sy
    # Jacobian clamp (normalised image coordinates): the FULL frame's edges plus 0.3 half fields of view (gsplat /
    # Brush), whatever the window, so a window render equals the crop of the full render (also for its in-frame part
    # when the window reaches outside the frame)
    mg = math.inf if jac_margin is None else 0.5 * float(jac_margin)
    lxp = (width - cx) / fx + mg * width / fx
    lxn = cx / fx + mg * width / fx
    lyp = (height - cy) / fy + mg * height / fy
    lyn = cy / fy + mg * height / fy

    Rd, td = _np64(R_wc, (3, 3)), _np64(t, (3,))
    R = torch.tensor(Rd, dtype=torch.float32, device=dev)
    tv = torch.tensor(td, dtype=torch.float32, device=dev)
    campos = torch.tensor(-Rd.T @ td, dtype=torch.float32, device=dev)      # camera centre in the world frame
    bgt = _tensor(bg, dev, (3,))
    deg = scene["sh_degree"] if sh_degree is None else min(int(sh_degree), scene["sh_degree"])

    # ---- per-Gaussian projection
    means = scene["means"]
    pc = means @ R.T + tv
    z = pc[:, 2]
    idx = ((z > near) & (z < far)).nonzero().squeeze(1)
    pc, z = pc[idx], z[idx]
    rz = 1.0 / z
    xn = (pc[:, 0] * rz).clamp(-lxn, lxp)
    yn = (pc[:, 1] * rz).clamp(-lyn, lyp)
    M = quat_to_rotmat(scene["rotations"][idx]) * scene["scales"][idx][:, None, :]   # R(q) diag(s)
    T0 = (fxo * rz)[:, None] * (R[0][None] - xn[:, None] * R[2][None])                 # rows of J @ W
    T1 = (fyo * rz)[:, None] * (R[1][None] - yn[:, None] * R[2][None])
    A0 = torch.einsum("nj,nji->ni", T0, M)
    A1 = torch.einsum("nj,nji->ni", T1, M)
    cxx, cxy, cyy = (A0 * A0).sum(1), (A0 * A1).sum(1), (A1 * A1).sum(1)
    a, b, c = cxx + blur, cxy, cyy + blur
    det = a * c - b * b
    op = scene["opacities"][idx]
    if antialiased:
        op = op * torch.sqrt(((cxx * cyy - cxy * cxy) / det).clamp_min(0.0))
    pt = torch.log(op / alpha_min)                       # alpha >= alpha_min  <=>  sigma <= pt
    ok = (det > 0) & (pt > 0) & torch.isfinite(det) & torch.isfinite(a) & torch.isfinite(c)
    pt_c = pt.clamp_min(0.0)
    rx = torch.sqrt(2.0 * pt_c * a.clamp_min(0.0))
    ry = torch.sqrt(2.0 * pt_c * c.clamp_min(0.0))
    u = fxo * pc[:, 0] * rz + cxo
    v = fyo * pc[:, 1] * rz + cyo
    ok &= (u + rx > 0) & (u - rx < ow) & (v + ry > 0) & (v - ry < oh) & torch.isfinite(u) & torch.isfinite(v)
    sel = ok.nonzero().squeeze(1)
    nk = int(sel.numel())
    tiles_x, tiles_y = (ow + TILE - 1) // TILE, (oh + TILE - 1) // TILE
    n_tiles, npix = tiles_x * tiles_y, TILE * TILE
    if stats is not None:
        stats.update(n_in_front=int(idx.numel()), n_visible=nk, tiles=n_tiles)

    acc_all = torch.zeros(n_tiles, npix, 5, device=dev)
    T_all = torch.ones(n_tiles, npix, device=dev)
    if nk:
        order = torch.argsort(z[sel], stable=True)       # front to back (camera z); ties keep the PLY order
        sel = sel[order]
        u, v, a, b, c, det, op, z, rx, ry = (q[sel] for q in (u, v, a, b, c, det, op, z, rx, ry))
        gi_all = idx[sel]
        dirs = means[gi_all] - campos
        dirs = dirs / dirs.norm(dim=1, keepdim=True).clamp_min(1e-12)
        col = (eval_sh(deg, scene["sh"][gi_all], dirs) + 0.5).clamp_min(0.0)
        # per-Gaussian tables (+ one null Gaussian at index nk used as padding: zero alpha everywhere)
        gtab = torch.stack([u, v, c / det, -b / det, a / det, -torch.log(op)], 1)
        gtab = torch.cat([gtab, torch.tensor([[0, 0, 0, 0, 0, 1e30]], dtype=torch.float32, device=dev)], 0)
        ftab = torch.cat([torch.cat([col, torch.ones_like(z)[:, None], z[:, None]], 1),
                          torch.zeros(1, 5, device=dev)], 0)
        # ---- tile lists: every (Gaussian, tile) pair of the alpha >= alpha_min bounding box
        tx0 = torch.floor((u - rx) / TILE).clamp(0, tiles_x - 1).long()
        tx1 = torch.floor((u + rx) / TILE).clamp(0, tiles_x - 1).long()
        ty0 = torch.floor((v - ry) / TILE).clamp(0, tiles_y - 1).long()
        ty1 = torch.floor((v + ry) / TILE).clamp(0, tiles_y - 1).long()
        wbox = tx1 - tx0 + 1
        counts = wbox * (ty1 - ty0 + 1)
        P = int(counts.sum())
        gid = torch.repeat_interleave(torch.arange(nk, device=dev), counts, output_size=P)
        local = torch.arange(P, device=dev) - (torch.cumsum(counts, 0) - counts)[gid]
        wb = wbox[gid]
        tid = (ty0[gid] + local // wb) * tiles_x + tx0[gid] + local % wb
        del local, wb
        tid, perm = torch.sort(tid.to(torch.int32), stable=True)   # stable: depth order kept inside a tile
        sorted_gid = gid[perm]
        del gid, perm
        tile_count = torch.bincount(tid.long(), minlength=n_tiles)
        tile_start = torch.cumsum(tile_count, 0) - tile_count
        del tid
        if stats is not None:
            sync()
            stats.update(pairs=P, t_setup=time.perf_counter() - t0)
        # ---- compositing
        lin = torch.arange(npix, device=dev)
        plx = (lin % TILE).float() + 0.5 - TILE / 2
        ply = (lin // TILE).float() + 0.5 - TILE / 2
        pixfeat = torch.stack([plx * plx, plx * ply, ply * ply, plx, ply, torch.ones_like(plx)], 1)   # (256, 6)
        all_t = torch.arange(n_tiles, device=dev)
        tcx = (all_t % tiles_x).float() * TILE + TILE / 2
        tcy = (all_t // tiles_x).float() * TILE + TILE / 2
        pix_ok = (((all_t % tiles_x)[:, None] * TILE + lin % TILE) < ow) & (((all_t // tiles_x)[:, None] * TILE + lin // TILE) < oh)
        act = (tile_count > 0).nonzero().squeeze(1)
        T_eff = pix_ok[act].float()
        T_out = torch.ones_like(T_eff)
        acc = torch.zeros(act.numel(), npix, 5, device=dev)
        if chunk_budget is None:
            free = torch.cuda.mem_get_info(dev)[0] if dev.type == "cuda" else 2 ** 31
            chunk_budget = int(max(2 ** 22, min(2 ** 26, free // 48)))
        cnt_act, st_act = tile_count[act], tile_start[act]
        s, iters, evals = 0, 0, 0
        while act.numel():
            n = act.numel()
            rem = int((cnt_act - s).max())
            K = int(min(rem, max(16, chunk_budget // (n * npix))))
            pos = s + torch.arange(K, device=dev)
            valid = pos[None, :] < cnt_act[:, None]
            gi = torch.where(valid, sorted_gid[(st_act[:, None] + pos[None, :]).clamp_max(P - 1)],
                             torch.full_like(pos, nk)[None, :])
            G = gtab[gi]                                 # (n, K, 6): u, v, conic a, b, c, -log(opacity)
            mx = G[..., 0] - tcx[act][:, None]
            my = G[..., 1] - tcy[act][:, None]
            ca, cb, cc = G[..., 2], G[..., 3], G[..., 4]
            coef = torch.stack([0.5 * ca, cb, 0.5 * cc, -(ca * mx + cb * my), -(cb * mx + cc * my),
                                0.5 * ca * mx * mx + cb * mx * my + 0.5 * cc * my * my + G[..., 5]], 1)  # (n, 6, K)
            S = torch.matmul(pixfeat, coef)              # (n, 256, K): sigma - log(opacity)
            A = S.neg_().exp_().clamp_(max=alpha_max)    # alpha
            A.masked_fill_(A < alpha_min, 0.0)
            om = 1.0 - A
            cp = torch.cumprod(om, dim=2).mul_(T_eff[:, :, None])   # transmittance after each Gaussian
            Tb = torch.div(cp, om, out=om)               # transmittance before each Gaussian
            Tb.masked_fill_(cp <= t_min, 0.0)            # stop rule: that Gaussian and all later ones are skipped
            W = A.mul_(Tb)                               # blending weights
            d = torch.bmm(W, ftab[gi])                   # (n, 256, 5): rgb, sum of weights, weighted z
            acc += d
            T_new = T_eff - d[..., 3]
            T_out = torch.where(T_eff > 0, T_new, T_out)
            T_eff = torch.where(cp[:, :, -1] <= t_min, torch.zeros_like(T_new), T_new)
            del S, A, om, cp, Tb, W, G, coef, gi, d
            s += K
            iters += 1
            evals += n * npix * K
            done = (cnt_act <= s) | ~(T_eff > 0).any(1)
            if bool(done.any()):
                r = act[done]
                acc_all[r], T_all[r] = acc[done], T_out[done]
                keep = ~done
                act, T_eff, T_out, acc, cnt_act, st_act = (q[keep] for q in (act, T_eff, T_out, acc, cnt_act, st_act))
        if stats is not None:
            stats.update(iterations=iters, evaluations=evals)

    def untile(x):
        x = x.reshape(tiles_y, tiles_x, TILE, TILE, *x.shape[2:]).transpose(1, 2)
        return x.reshape(tiles_y * TILE, tiles_x * TILE, *x.shape[4:])[:oh, :ow]

    acc_img, T_img = untile(acc_all), untile(T_all)
    img = (acc_img[..., :3] + T_img[..., None] * bgt).clamp_(0.0, 1.0)
    if stats is not None:
        sync()
        stats["t_total"] = time.perf_counter() - t0
    if not (return_alpha or return_depth):
        return img
    out = {"image": img}
    alpha = 1.0 - T_img
    if return_alpha:
        out["alpha"] = alpha
    if return_depth:
        out["depth"] = torch.where(acc_img[..., 3] > 0, acc_img[..., 4] / acc_img[..., 3].clamp_min(1e-12),
                                   torch.zeros_like(alpha))
    return out


# --------------------------------------------------------------------------------------------------- utilities

def to_uint8(img) -> np.ndarray:
    a = img.detach().float().cpu().numpy() if torch.is_tensor(img) else np.asarray(img, np.float64)
    return np.clip(np.round(a * 255.0), 0, 255).astype(np.uint8)


def psnr(a, b) -> float:
    """PSNR in dB of two images in [0, 1] (tensors or arrays; uint8 arrays are divided by 255)."""
    def f(x):
        if torch.is_tensor(x):
            x = x.detach().double().cpu().numpy()
        x = np.asarray(x)
        return x.astype(np.float64) / 255.0 if x.dtype == np.uint8 else x.astype(np.float64)
    mse = float(np.mean((f(a) - f(b)) ** 2))
    return float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)


def _signed_perms():
    import itertools
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            for r, (cc, sg) in enumerate(zip(perm, signs)):
                M[r, cc] = sg
            yield M


def frame_evidence(scene: dict, points3d, n_sample: int = 20000, seed: int = 0) -> list:
    """Nearest-neighbour distances from the Gaussian means (mapped by each of the 48 signed axis permutations M,
    x_colmap = M x_ply) to the COLMAP points3D. Brush initialises the Gaussians on these points, so the correct map
    has a much smaller median distance. Returns rows sorted by median distance."""
    from scipy.spatial import cKDTree
    pts = read_colmap_points3d(points3d) if not isinstance(points3d, np.ndarray) else points3d
    means = scene["means"].detach().cpu().numpy().astype(np.float64)
    rng = np.random.default_rng(seed)
    sub = means[rng.choice(len(means), min(n_sample, len(means)), replace=False)]
    tree = cKDTree(pts)
    rows = []
    for M in _signed_perms():
        dist, _ = tree.query(sub @ M.T)
        rows.append({"M": M.astype(int).tolist(), "det": int(round(np.linalg.det(M))),
                     "median_m": float(np.median(dist)), "frac_lt_1cm": float(np.mean(dist < 0.01))})
    return sorted(rows, key=lambda r: r["median_m"])


def eval_cameras(data_dir, step: int = 2000) -> list:
    """The Brush eval cameras of a dataset: [(name, png_path, image row, camera)] for out/eval_<step>/*.png."""
    data_dir = Path(data_dir)
    cams = read_colmap_cameras(data_dir / "sparse" / "0" / "cameras.txt")
    rows = {Path(r["name"]).stem: r for r in read_colmap_images(data_dir / "sparse" / "0" / "images.txt")}
    out = []
    for png in sorted((data_dir / "out" / f"eval_{step}").glob("*.png")):
        r = rows.get(png.stem)
        if r is not None:
            out.append((png.stem, png, r, cams[r["camera_id"]]))
    return out


def validate(data_dir=DEFAULT_DATA, step: int = 2000, device=None, verbose: bool = True, limit: int | None = None,
             **render_kw) -> dict:
    """Render the Brush eval cameras at the eval PNG size and compare numerically (PSNR) with Brush's renders."""
    from PIL import Image
    data_dir = Path(data_dir)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    scene = to_device(load_ply(data_dir / "out" / f"export_{step}.ply"), dev)
    rows = []
    for name, png, r, cam in eval_cameras(data_dir, step)[:limit]:
        ref = np.asarray(Image.open(png).convert("RGB"))
        h, w = ref.shape[:2]
        st = {}
        img = render(scene, r["R"], r["tvec"], cam["fx"], cam["fy"], cam["cx"], cam["cy"], cam["width"],
                     cam["height"], out_size=(w, h), stats=st, **render_kw)
        mine = img.cpu().numpy()
        rows.append({"name": name, "size": [w, h], "psnr": psnr(mine, ref), "psnr_uint8": psnr(to_uint8(mine), ref),
                     "mae_255": float(np.mean(np.abs(mine * 255.0 - ref))), "t_s": st["t_total"]})
        if verbose:
            print(f"  {name}  {w}x{h}  PSNR {rows[-1]['psnr']:.2f} dB (uint8 {rows[-1]['psnr_uint8']:.2f})  "
                  f"MAE {rows[-1]['mae_255']:.3f}/255  {st['t_total'] * 1000:.0f} ms", flush=True)
    del scene
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    res = {"n": len(rows), "mean_psnr": float(np.mean([r["psnr"] for r in rows])) if rows else float("nan"),
           "mean_psnr_uint8": float(np.mean([r["psnr_uint8"] for r in rows])) if rows else float("nan"),
           "min_psnr": float(min(r["psnr"] for r in rows)) if rows else float("nan"), "rows": rows}
    if verbose:
        print(f"mean PSNR {res['mean_psnr']:.2f} dB over {res['n']} eval images (min {res['min_psnr']:.2f})")
    return res


def replicate_scene(scene: dict, k: int, seed: int = 0) -> dict:
    """A denser synthetic stand-in for timing: k jittered copies of each Gaussian, scales / k^(1/3)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = dict(scene)
    n = scene["n"]
    dev = scene["means"].device
    sc = scene["scales"].repeat(k, 1)
    jit = torch.randn(n * k, 3, generator=g).to(dev) * sc.max(1, keepdim=True).values
    out["means"] = scene["means"].repeat(k, 1) + jit
    out["scales"] = sc / k ** (1.0 / 3.0)
    out["log_scales"] = torch.log(out["scales"])
    for key in ("rotations", "opacities", "opacity_logits", "sh"):
        out[key] = scene[key].repeat(k, *([1] * (scene[key].dim() - 1)))
    out["n"] = n * k
    return out


BENCH_CASES = (("full_1920x1080", None, None),
               ("window_576x768_at_1x", (672, 156, 1248, 924), (576, 768)),
               ("window_810x1080_to_576x768", (555, 0, 1365, 1080), (576, 768)),
               ("window_288x384_to_576x768", (816, 348, 1104, 732), (576, 768)))


def bench(data_dir=DEFAULT_DATA, step: int = 2000, replicate: int = 1, repeats: int = 3, device=None,
          verbose: bool = True) -> dict:
    """Time a full-frame render and 576x768 window renders (BENCH_CASES) at every 4th eval camera (13 -> 4 cameras);
    the first call of the process (CUDA start-up) is timed separately."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    scene = to_device(load_ply(Path(data_dir) / "out" / f"export_{step}.ply"), dev)
    if replicate > 1:
        scene = replicate_scene(scene, replicate)
    cams = eval_cameras(data_dir, step)[::4]
    res = {"n_gaussians": scene["n"], "cameras": [c[0] for c in cams], "device": str(dev)}
    st = {}
    _, _, r, cam = cams[0]
    args0 = (scene, r["R"], r["tvec"], cam["fx"], cam["fy"], cam["cx"], cam["cy"], cam["width"], cam["height"])
    render(*args0, stats=st)
    res["first_call_s"] = st["t_total"]
    for label, window, out_size in BENCH_CASES:
        times, rows = [], []
        for _, _, r, cam in cams:
            args = (scene, r["R"], r["tvec"], cam["fx"], cam["fy"], cam["cx"], cam["cy"], cam["width"], cam["height"])
            render(*args, window=window, out_size=out_size)                     # warm-up
            best = math.inf
            for _ in range(repeats):
                st = {}
                render(*args, window=window, out_size=out_size, stats=st)
                best = min(best, st["t_total"])
            times.append(best)
            rows.append({k: st.get(k) for k in ("n_visible", "pairs", "iterations")})
        res[label] = {"window": window, "out_size": out_size, "best_s_per_camera": times,
                      "max_s": max(times), "mean_s": float(np.mean(times)), "stats_per_camera": rows}
        if verbose:
            print(f"  {label}: mean {np.mean(times):.3f} s, max {max(times):.3f} s over {len(times)} cameras "
                  f"(pairs {[q['pairs'] for q in rows]})", flush=True)
    del scene, args0
    if dev.type == "cuda":
        res["peak_mem_gb"] = torch.cuda.max_memory_allocated(dev) / 1e9
        torch.cuda.empty_cache()
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("validate", "frame", "bench"):
        q = sub.add_parser(name)
        q.add_argument("--data", type=Path, default=DEFAULT_DATA)
        q.add_argument("--step", type=int, default=2000)
        q.add_argument("--device", default=None)
        q.add_argument("--json", type=Path, default=None)
        if name == "validate":
            q.add_argument("--alpha-max", type=float, default=0.999)
        if name == "bench":
            q.add_argument("--replicate", type=int, default=1)
            q.add_argument("--repeats", type=int, default=3)
    a = p.parse_args(argv)
    if a.cmd == "validate":
        res = validate(a.data, a.step, a.device, alpha_max=a.alpha_max)
    elif a.cmd == "frame":
        scene = load_ply(a.data / "out" / f"export_{a.step}.ply")
        res = {"rows": frame_evidence(scene, a.data / "sparse" / "0" / "points3D.txt")}
        for row in res["rows"][:5]:
            print(f"  M {row['M']} det {row['det']:+d}: median NN {row['median_m'] * 1000:.1f} mm, "
                  f"<1 cm {row['frac_lt_1cm']:.3f}")
    else:
        res = bench(a.data, a.step, a.replicate, a.repeats, a.device)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
