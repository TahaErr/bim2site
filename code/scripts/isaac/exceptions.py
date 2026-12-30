"""The rule for frames that fail through a browser error (M4 Task 15, the M4 design's section 8.9).

A pixel is a hidden-surface pixel when the surface that the browser labels there lies behind the surface that Isaac
Sim sees along the pixel's ray. The scene geometry decides it, not the stored depths, since the browser's depths hold
whole millimetres and the gaps involved are about one: for each pixel of the mask, the ray through its centre from the
camera at the record's pose (encode.pixel_directions); t0 is the first hit among all the scene's triangles
(raycast.SceneMeshes of the record's scene draw: element bodies, the drawn parts with their host's id, page props and
clutter items, and the ground) and t_b the first hit of the browser's labelled geometry, chosen by the browser's
instance and class (inst.png's value - 1 is the element's id for a body, the host's id for a part, a page prop's id
for a prop; raycast.first_hit's only = (id, class)). The pixel is hidden when t_b > t0 + TOL_M along the optical axis.
A ray that misses the browser's geometry, and a pixel that the browser labels ground or sky, is never hidden.

A frame that fails the label comparison is an explained exception when, with its hidden-surface pixels set aside, it
passes every rule of compare.LIMITS. Such frames are counted apart and reported with the reason and the number of
pixels set aside; every other failure stays a failure, and the limits do not change.

Interface:
    TOL_M = 0.0001; REASON: the reason that the report gives.
    hidden_pixels(pose, browser_sem, browser_inst, mask, meshes) -> bool (H, W)
    frame_details(ref, got, hosts=None) -> {codes, kept, aligned, stats}: compare's category code per pixel, the kept
        pixels, the alignment pixels and compare_frame's statistics of a frame pair.
    failing_mask(details) -> bool (H, W): the kept pixels that count against a limit (cross-tier ties, other pixels)
        and the alignment pixels.
    explain(details, hidden) -> {explained, set_aside, categories_after, passes_after}: the frame's categories counted
        again without the hidden pixels and judged by compare's limits (depth_within_3mm stays, since a hidden pixel's
        instances differ and the depth statistics use only pixels whose instances agree).
"""
from __future__ import annotations

import math

import numpy as np

import compare
import encode
import labels
import raycast

TOL_M = 0.0001
REASON = ("the browser labelled a surface that lies behind the first surface along the pixel's ray (a hidden-surface "
          "pixel of the browser's label pass)")


def hidden_pixels(pose: dict, browser_sem, browser_inst, mask, meshes) -> np.ndarray:
    """The hidden-surface pixels of the mask (module docstring)."""
    sem = np.asarray(browser_sem)
    inst = np.asarray(browser_inst)
    mask = np.asarray(mask, bool)
    out = np.zeros(mask.shape, bool)
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return out
    dirs = encode.pixel_directions(pose, rows, cols)
    origin = np.array([float(pose["x"]), float(pose["y"]), float(pose["z"])])
    never = (labels.CODE["ground"], labels.SKY)
    for k in range(len(rows)):
        cls, value = int(sem[rows[k], cols[k]]), int(inst[rows[k], cols[k]])
        if cls in never or value == 0:
            continue
        d = dirs[k]
        norm = float(np.linalg.norm(d))
        t0 = raycast.first_hit(meshes, origin, d)[0]
        if not math.isfinite(t0):
            continue
        tb = raycast.first_hit(meshes, origin, d, only=(value - 1, cls))[0]
        if not math.isfinite(tb):
            continue
        out[rows[k], cols[k]] = tb / norm > t0 / norm + TOL_M       # depths along the optical axis
    return out


def frame_details(ref: dict, got: dict, hosts=None) -> dict:
    """compare's per-pixel categories, kept and alignment pixels and statistics of a frame pair."""
    codes, kept, _ = compare._classify(ref, got, compare.TIE_MM, hosts)
    rs, ri, gs, gi = ref["sem"], ref["inst"], got["sem"], got["inst"]
    aligned = compare._ALIGNED[rs] & compare._ALIGNED[gs] & ((rs != gs) | (ri != gi))
    return {"codes": codes, "kept": kept, "aligned": aligned, "stats": compare.compare_frame(ref, got, hosts=hosts)}


def failing_mask(details: dict) -> np.ndarray:
    """The pixels that count against a limit: kept cross-tier ties and other pixels, and alignment pixels."""
    codes = details["codes"]
    return (details["kept"] & ((codes == 4) | (codes >= 7))) | details["aligned"]


def explain(details: dict, hidden) -> dict:
    """The frame judged again with its hidden-surface pixels set aside (module docstring)."""
    codes, kept, aligned, stats = details["codes"], details["kept"], details["aligned"], details["stats"]
    keep = ~np.asarray(hidden, bool)
    count = np.bincount(codes[keep].ravel(), minlength=len(compare.CATEGORIES))
    n_kept = int(np.count_nonzero(kept & keep))
    after = dict(stats)
    after.update({"kept": n_kept, "boundary": int(count[2]), "tie": int(count[3] + count[4]),
                  "cross_tier": int(count[4]), "offset": int(count[5]), "far": int(count[6]),
                  "class_error": int(count[7]), "other": int(count[7] + count[8]),
                  "alignment": int(np.count_nonzero(aligned & keep))})
    after["other_share"] = after["other"] / n_kept if n_kept else 0.0
    after["cross_tier_share"] = after["cross_tier"] / n_kept if n_kept else 0.0
    passes_after = bool(n_kept) and compare.frame_passes(after)
    return {"explained": bool(passes_after and not compare.frame_passes(stats)),
            "set_aside": int(np.count_nonzero(~keep & kept)),
            "categories_after": {name: int(count[i]) for i, name in enumerate(compare.CATEGORIES)},
            "passes_after": bool(passes_after)}
