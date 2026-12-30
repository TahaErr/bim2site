"""Tests of gs_render.py: synthetic scenes of hand-made Gaussians, plus the smoke-set checks against Brush's own eval
renders and COLMAP points (skipped when the files are missing).

Run: python -B -m pytest -p no:cacheprovider scripts/cmp728/test_gs_render.py -q
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gs_render as G  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SMOKE = G.DEFAULT_DATA
HAVE_SMOKE = (SMOKE / "out" / "export_2000.ply").is_file() and (SMOKE / "sparse" / "0" / "images.txt").is_file()

W, H, FX, FY, CX, CY = 320, 240, 400.0, 300.0, 160.0, 120.0


def dc_for(rgb):
    """f_dc giving colour rgb at SH degree 0 (colour = 0.5 + C0 * f_dc)."""
    return (np.asarray(rgb, np.float64) - 0.5) / G.SH_C0


def make_scene(means, scales, opacities, dc, rest=None, quats=None):
    """A scene dict as load_ply returns it, from activated parameters (scales linear, opacities in (0, 1))."""
    means = np.asarray(means, np.float64).reshape(-1, 3)
    n = len(means)
    scales = np.broadcast_to(np.asarray(scales, np.float64).reshape(n, -1), (n, 3))
    opac = np.asarray(opacities, np.float64).reshape(n)
    sh = np.zeros((n, 16, 3))
    sh[:, 0] = np.asarray(dc, np.float64).reshape(n, 3)
    if rest is not None:
        sh[:, 1:] = rest
    q = np.tile([1.0, 0, 0, 0], (n, 1)) if quats is None else np.asarray(quats, np.float64).reshape(n, 4)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    t = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32, device=DEV)
    return {"means": t(means), "scales": t(scales), "log_scales": t(np.log(scales)), "rotations": t(q),
            "opacities": t(opac), "opacity_logits": t(np.log(opac / (1 - opac))), "sh": t(sh), "sh_degree": 3,
            "n": n, "comments": [], "vertical_axis": None}


def rot_xyz(ax, ay, az):
    cx_, sx_, cy_, sy_, cz_, sz_ = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx_, -sx_], [0, sx_, cx_]])
    Ry = np.array([[cy_, 0, sy_], [0, 1, 0], [-sy_, 0, cy_]])
    Rz = np.array([[cz_, -sz_, 0], [sz_, cz_, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


POSE_R = rot_xyz(0.3, -0.5, 0.2)
POSE_T = np.array([0.4, -0.2, 1.5])


def to_world(p_cam):
    """World point seen at camera-space p_cam by the camera (POSE_R, POSE_T)."""
    return POSE_R.T @ (np.asarray(p_cam, np.float64) - POSE_T)


def np_img(x):
    return x.detach().cpu().numpy().astype(np.float64)


# ----------------------------------------------------------------------------------------------- projection

def test_single_isotropic_gaussian_position_and_radius():
    u0, v0, z, s, op = 200.5, 100.5, 4.0, 0.02, 0.8            # projects onto the centre of pixel (row 100, col 200)
    xc, yc = (u0 - CX) * z / FX, (v0 - CY) * z / FY
    sc = make_scene([to_world([xc, yc, z])], [s], [op], [dc_for([1, 1, 1])])
    out = G.render(sc, POSE_R, POSE_T, FX, FY, CX, CY, W, H, return_alpha=True, return_depth=True)
    alpha, img = np_img(out["alpha"]), np_img(out["image"])
    # analytic EWA covariance (perspective Jacobian at the mean, isotropic 3D Gaussian) + 0.3 px^2 dilation
    J = np.array([[FX / z, 0, -FX * xc / z ** 2], [0, FY / z, -FY * yc / z ** 2]])
    cov = s * s * J @ J.T + 0.3 * np.eye(2)
    jj, ii = np.meshgrid(np.arange(W) + 0.5 - u0, np.arange(H) + 0.5 - v0)
    d = np.stack([jj, ii], -1)
    sig = 0.5 * np.einsum("...i,ij,...j->...", d, np.linalg.inv(cov), d)
    expect = np.minimum(0.99, op * np.exp(-sig))
    expect[expect < 1 / 255] = 0
    assert np.unravel_index(np.argmax(alpha), alpha.shape) == (100, 200)
    assert np.abs(alpha - expect).max() < 2e-5
    assert np.abs(img - expect[..., None]).max() < 2e-5     # white Gaussian on black: colour = alpha
    # centroid of the (symmetric, truncated) footprint = projected mean in pixel-centre coordinates
    assert abs((alpha * (jj + u0)).sum() / alpha.sum() - u0) < 1e-3
    assert abs((alpha * (ii + v0)).sum() / alpha.sum() - v0) < 1e-3
    # radius: half-width of the alpha >= 1/255 support along the centre row / column, and of its bounding box
    pt, inv = math.log(255 * op), np.linalg.inv(cov)
    for line, r_exp in ((alpha[100], math.sqrt(2 * pt / inv[0, 0])), (alpha[:, 200], math.sqrt(2 * pt / inv[1, 1])),
                        (alpha.max(0), math.sqrt(2 * pt * cov[0, 0])), (alpha.max(1), math.sqrt(2 * pt * cov[1, 1]))):
        nz = np.nonzero(line)[0]
        r_px = (nz.max() - nz.min()) / 2
        assert r_px <= r_exp < r_px + 1.0, (r_px, r_exp)    # pixel centres at integer offsets from the mean
    assert cov[0, 0] > 1.5 * cov[1, 1]                       # fx != fy: the footprint is anisotropic
    assert abs(np_img(out["depth"])[100, 200] - z) < 1e-4


def test_gaussian_behind_camera_or_at_near_plane_is_dropped():
    sc = make_scene([to_world([0, 0, -2.0]), to_world([0, 0, 0.005])], [0.05, 0.001], [0.9, 0.9],
                    [dc_for([1, 1, 1])] * 2)
    img = np_img(G.render(sc, POSE_R, POSE_T, FX, FY, CX, CY, W, H))
    assert img.max() == 0.0


# --------------------------------------------------------------------------------------------- compositing

def test_two_overlapping_gaussians_composite_in_depth_order():
    c = (CX + 0.5, CY + 0.5)                                   # a pixel centre: (row 120, col 160)
    def at(z):
        return to_world([(c[0] - CX) * z / FX, (c[1] - CY) * z / FY, z])
    red, blue = dc_for([1, 0, 0]), dc_for([0, 0, 1])
    near_red = make_scene([at(2.0), at(4.0)], [0.05, 0.1], [0.6, 0.7], [red, blue])
    swapped_idx = make_scene([at(4.0), at(2.0)], [0.1, 0.05], [0.7, 0.6], [blue, red])
    near_blue = make_scene([at(4.0), at(2.0)], [0.05, 0.1], [0.6, 0.7], [red, blue])
    p = [np_img(G.render(s, POSE_R, POSE_T, FX, FY, CX, CY, W, H))[120, 160] for s in (near_red, swapped_idx, near_blue)]
    np.testing.assert_allclose(p[0], [0.6, 0.0, 0.4 * 0.7], atol=1e-5)    # red in front, blue behind
    np.testing.assert_allclose(p[1], p[0], atol=1e-6)                     # order of the arrays is irrelevant
    np.testing.assert_allclose(p[2], [0.6 * 0.3, 0.0, 0.7], atol=1e-5)    # blue in front now


def test_transmittance_early_stop_and_background():
    def at(z):
        return to_world([0.5 * z / FX, 0.5 * z / FY, z])          # centre of pixel (row 120, col 160)
    cols = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]
    sc = make_scene([at(z) for z in (1.0, 2.0, 3.0, 4.0)], [0.02, 0.04, 0.06, 0.08], [0.9, 0.9, 0.9, 0.95],
                    [dc_for(c) for c in cols])
    bg = (0.2, 0.4, 0.6)
    out = G.render(sc, POSE_R, POSE_T, FX, FY, CX, CY, W, H, bg=bg, return_alpha=True)
    # T: 1 -> 0.1 -> 0.01 -> 0.001; the 4th would take it to 5e-5 <= 1e-4, so the pixel stops before it
    expect = 0.9 * np.array(cols[0]) + 0.09 * np.array(cols[1]) + 0.009 * np.array(cols[2]) + 0.001 * np.array(bg)
    np.testing.assert_allclose(np_img(out["image"])[120, 160], expect, atol=1e-5)
    assert abs(np_img(out["alpha"])[120, 160] - 0.999) < 1e-5
    full = np_img(G.render(sc, POSE_R, POSE_T, FX, FY, CX, CY, W, H, bg=bg, t_min=0.0))[120, 160]
    np.testing.assert_allclose(full, expect + 0.001 * 0.95 * (np.array(cols[3]) - np.array(bg)), atol=1e-5)
    # far from every Gaussian the background shows through
    np.testing.assert_allclose(np_img(out["image"])[5, 5], bg, atol=1e-6)


# ---------------------------------------------------------------------------------------------------- colour

def test_sh_degree0_colour_is_half_plus_c0_dc():
    dc = np.array([0.3, -0.4, 1.1])
    sc = make_scene([to_world([0.5 * 3 / FX, 0.5 * 3 / FY, 3.0])], [0.05], [0.9], [dc])
    px = np_img(G.render(sc, POSE_R, POSE_T, FX, FY, CX, CY, W, H))[120, 160]
    np.testing.assert_allclose(px, 0.9 * (0.5 + G.SH_C0 * dc), atol=1e-5)
    # negative colours are clamped at 0 before compositing
    sc = make_scene([to_world([0.5 * 3 / FX, 0.5 * 3 / FY, 3.0])], [0.05], [0.9], [[-3.0, 0.0, 0.0]])
    px = np_img(G.render(sc, POSE_R, POSE_T, FX, FY, CX, CY, W, H))[120, 160]
    np.testing.assert_allclose(px, [0.0, 0.45, 0.45], atol=1e-5)


def test_sh_higher_degrees_use_view_direction_from_camera_centre():
    # identity pose, Gaussian on the optical axis: d = (0, 0, 1), where only Y_1^0, Y_2^0, Y_3^0 are non-zero
    rest = np.zeros((1, 15, 3))
    rest[0, 1] = [0.2, -0.1, 0.05]        # k=1 (sh[2]: +C1 z)
    rest[0, 5] = [0.1, 0.1, -0.2]         # k=5 (sh[6]: C2[2] (2zz - xx - yy))
    rest[0, 11] = [-0.1, 0.3, 0.1]        # k=11 (sh[12]: C3[3] z (2zz - 3xx - 3yy))
    rest[0, 0] = rest[0, 2] = 7.0         # sh[1], sh[3] multiply y and x: zero on the axis
    dc = np.array([0.1, 0.2, 0.3])
    sc = make_scene([[0.5 * 3 / FX, 0.5 * 3 / FY, 3.0]], [0.05], [0.9], [dc], rest=rest)
    I, t0 = np.eye(3), np.zeros(3)
    d = np.array([0.5 * 3 / FX, 0.5 * 3 / FY, 3.0])
    d /= np.linalg.norm(d)                # (almost) the axis; evaluate the full formula at the exact direction
    x, y, z = d
    sh = np.concatenate([dc[None], rest[0]], 0)
    col = (G.SH_C0 * sh[0] - G.SH_C1 * y * sh[1] + G.SH_C1 * z * sh[2] - G.SH_C1 * x * sh[3]
           + G.SH_C2[2] * (2 * z * z - x * x - y * y) * sh[6] + G.SH_C2[0] * x * y * sh[4]
           + G.SH_C2[1] * y * z * sh[5] + G.SH_C2[3] * x * z * sh[7] + G.SH_C2[4] * (x * x - y * y) * sh[8]
           + G.SH_C3[3] * z * (2 * z * z - 3 * x * x - 3 * y * y) * sh[12] + G.SH_C3[2] * y * (4 * z * z - x * x - y * y) * sh[11]
           + G.SH_C3[4] * x * (4 * z * z - x * x - y * y) * sh[13]) + 0.5
    px = np_img(G.render(sc, I, t0, FX, FY, CX, CY, W, H))[120, 160]
    np.testing.assert_allclose(px, 0.9 * np.maximum(col, 0), atol=1e-4)
    px0 = np_img(G.render(sc, I, t0, FX, FY, CX, CY, W, H, sh_degree=0))[120, 160]
    np.testing.assert_allclose(px0, 0.9 * (0.5 + G.SH_C0 * dc), atol=1e-5)


# ------------------------------------------------------------------------------------------------------ PLY

def ply_bytes(fields: dict) -> bytes:
    """A binary little-endian PLY with the vertex properties in sorted-name order, as Brush writes them."""
    names = sorted(fields)
    n = len(next(iter(fields.values())))
    head = ["ply", "format binary_little_endian 1.0", "comment Exported from Brush", "comment Vertical axis: y",
            "comment SH degree: 3", f"element vertex {n}"] + [f"property float {k}" for k in names] + ["end_header"]
    arr = np.zeros(n, dtype=[(k, "<f4") for k in names])
    for k in names:
        arr[k] = fields[k]
    return ("\n".join(head) + "\n").encode("ascii") + arr.tobytes()


def test_load_ply_maps_fields_by_name_and_activates():
    rng = np.random.default_rng(1)
    n = 5
    f = {k: rng.normal(size=n) for k in ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
                                         "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")}
    for i in range(45):
        f[f"f_rest_{i}"] = 1000.0 * np.arange(n) + i          # value encodes (Gaussian, rest index)
    sc = G.load_ply(ply_bytes(f))
    assert sc["n"] == n and sc["sh_degree"] == 3 and sc["sh"].shape == (n, 16, 3) and sc["vertical_axis"] == "y"
    sh = sc["sh"].numpy()
    for c in range(3):
        for k in range(15):                                  # standard 3DGS layout: f_rest_{c * 15 + k} -> sh[1 + k, c]
            np.testing.assert_allclose(sh[:, 1 + k, c], 1000.0 * np.arange(n) + c * 15 + k)
        np.testing.assert_allclose(sh[:, 0, c], f[f"f_dc_{c}"], rtol=1e-6)
    np.testing.assert_allclose(sc["means"].numpy(), np.stack([f["x"], f["y"], f["z"]], 1), rtol=1e-6)
    np.testing.assert_allclose(sc["scales"].numpy(), np.exp(np.stack([f[f"scale_{i}"] for i in range(3)], 1)), rtol=1e-5)
    np.testing.assert_allclose(sc["opacities"].numpy(), 1 / (1 + np.exp(-f["opacity"])), rtol=1e-5)
    q = np.stack([f[f"rot_{i}"] for i in range(4)], 1)
    np.testing.assert_allclose(sc["rotations"].numpy(), q / np.linalg.norm(q, axis=1, keepdims=True), rtol=1e-5, atol=1e-6)


def test_loaded_rotation_and_scale_shape_the_footprint():
    # an elongated Gaussian (x scale 4x the y scale) rotated 90 deg about the camera z axis by rot = (w, x, y, z)
    f = {"x": [0.5 * 4 / FX], "y": [0.5 * 4 / FY], "z": [4.0], "f_dc_0": [dc_for([1, 1, 1])[0]],
         "f_dc_1": [dc_for([1, 1, 1])[1]], "f_dc_2": [dc_for([1, 1, 1])[2]], "opacity": [2.0],
         "scale_0": [math.log(0.08)], "scale_1": [math.log(0.02)], "scale_2": [math.log(0.02)],
         "rot_0": [math.cos(math.pi / 4)], "rot_1": [0.0], "rot_2": [0.0], "rot_3": [math.sin(math.pi / 4)]}
    for i in range(45):
        f[f"f_rest_{i}"] = [0.0]
    sc = G.to_device(G.load_ply(ply_bytes(f)), DEV)
    a = np_img(G.render(sc, np.eye(3), np.zeros(3), FX, FY, CX, CY, W, H, return_alpha=True)["alpha"])
    row, colm = np.nonzero(a[120])[0], np.nonzero(a[:, 160])[0]
    # after the 90 deg turn the long axis is the image y axis: 0.08 * FY / 4 = 6 px sigma vs 0.02 * FX / 4 = 2 px
    assert (colm.max() - colm.min()) > 2.5 * (row.max() - row.min())


# --------------------------------------------------------------------------------------------------- windows

def random_scene(n=3000, n_near=40, seed=0):
    """n Gaussians in the view, plus n_near close ones beside the frustum (x/z beyond the Jacobian clamp limit) whose
    footprints still reach into the frame."""
    rng = np.random.default_rng(seed)
    pc = np.stack([rng.uniform(-1.2, 1.2, n), rng.uniform(-0.9, 0.9, n), rng.uniform(1.5, 6.0, n)], 1)
    zn = rng.uniform(0.05, 0.4, n_near)
    side = rng.choice([-1.0, 1.0], n_near)
    near = np.stack([side * rng.uniform(0.6, 0.9, n_near) * zn, rng.uniform(-0.3, 0.3, n_near) * zn, zn], 1)
    pc = np.concatenate([pc, near], 0)
    pw = (pc - POSE_T) @ POSE_R                                # rows: R^T (p - t)
    m = n + n_near
    rest = rng.normal(scale=0.2, size=(m, 15, 3))
    scales = np.concatenate([rng.uniform(0.005, 0.08, (n, 3)), rng.uniform(0.05, 0.3, (n_near, 3)) * zn[:, None]], 0)
    return make_scene(pw, scales, rng.uniform(0.05, 0.95, m), rng.normal(size=(m, 3)), rest=rest,
                      quats=rng.normal(size=(m, 4)))


def test_window_render_equals_crop_of_full_render():
    sc = random_scene()
    full = np_img(G.render(sc, POSE_R, POSE_T, FX, FY, CX, CY, W, H))
    assert full.std() > 0.05                                   # the scene is not empty
    x0, y0 = 37, 21
    win = np_img(G.render(sc, POSE_R, POSE_T, FX, FY, CX, CY, W, H, window=(x0, y0, x0 + 144, y0 + 192)))
    assert win.shape == (192, 144, 3)
    assert np.abs(win - full[y0:y0 + 192, x0:x0 + 144]).max() < 1e-4
    # a window rendered at 2x its size equals the crop of a 2x full render
    full2 = np_img(G.render(sc, POSE_R, POSE_T, 2 * FX, 2 * FY, 2 * CX, 2 * CY, 2 * W, 2 * H))
    win2 = np_img(G.render(sc, POSE_R, POSE_T, FX, FY, CX, CY, W, H, window=(40, 24, 112, 120), out_size=(144, 192)))
    assert np.abs(win2 - full2[48:240, 80:224]).max() < 1e-4
    # window=None with out_size renders the whole frame at that size
    half = np_img(G.render(sc, POSE_R, POSE_T, FX, FY, CX, CY, W, H, out_size=(W // 2, H // 2)))
    half_ref = np_img(G.render(sc, POSE_R, POSE_T, FX / 2, FY / 2, CX / 2, CY / 2, W // 2, H // 2))
    assert np.abs(half - half_ref).max() < 1e-4
    # a window reaching outside the frame: its in-frame part is the crop of the full render
    out = np_img(G.render(sc, POSE_R, POSE_T, FX, FY, CX, CY, W, H, window=(-40, 100, 104, 292)))
    assert out.shape == (192, 144, 3)
    assert np.abs(out[:140, 40:] - full[100:240, 0:104]).max() < 1e-4


def test_jacobian_clamp_matters_for_gaussians_beside_the_frustum():
    sc = random_scene(n=0, n_near=40, seed=5)                  # only the close Gaussians beside the frustum
    a = np_img(G.render(sc, POSE_R, POSE_T, FX, FY, CX, CY, W, H))
    b = np_img(G.render(sc, POSE_R, POSE_T, FX, FY, CX, CY, W, H, jac_margin=None))
    assert a.max() > 0.05 and np.abs(a - b).max() > 0.05      # the clamp is active in the window test above


def test_chunking_does_not_change_the_result():
    sc = random_scene(seed=3)
    a = np_img(G.render(sc, POSE_R, POSE_T, FX, FY, CX, CY, W, H))
    b = np_img(G.render(sc, POSE_R, POSE_T, FX, FY, CX, CY, W, H, chunk_budget=1))      # 16 Gaussians per chunk
    assert np.abs(a - b).max() < 1e-4


# ----------------------------------------------------------------------------------------------- smoke set

@pytest.mark.skipif(not HAVE_SMOKE, reason="smoke set missing")
def test_smoke_ply_frame_is_the_colmap_frame():
    sc = G.load_ply(SMOKE / "out" / "export_2000.ply")
    rows = G.frame_evidence(sc, SMOKE / "sparse" / "0" / "points3D.txt", n_sample=5000)
    assert rows[0]["M"] == np.eye(3, dtype=int).tolist()
    assert rows[1]["median_m"] > 5 * rows[0]["median_m"]


@pytest.mark.skipif(not (HAVE_SMOKE and (SMOKE / "out" / "eval_2000").is_dir()), reason="smoke set missing")
def test_smoke_set_psnr_vs_brush_eval_renders():
    res = G.validate(SMOKE, 2000, device=DEV, verbose=False, limit=None if DEV.type == "cuda" else 2)
    assert res["n"] == (13 if DEV.type == "cuda" else 2)
    assert res["mean_psnr"] >= 35.0, res
    assert res["min_psnr"] >= 35.0, res
