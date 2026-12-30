"""The tie rule (the M4 addendum of 12 Dec 2026; the M4 design's section 8.5 and section 2, item 17): the labels of the
camera, the D455 and the LiDARs on coplanar faces in the browser's order, as the colour image shows them, while depth
and ranges stay those of the true geometry.

A flat run (a tour run's flat pass) sees the draw's flat stage, the true geometry, on which RTX settles the coplanar
faces of two elements in an order of its own; its tie run (the tie pass) sees the draw's inset stage, whose tie inset
(inset.py) and panel inset settle them in the browser's order (slab, then column and wall, then stair and other, beam
last), and from which the colour pass renders the colour image. A pixel or a return takes the tie run's class and
instance (for a return, its class and element) where both runs see a labelled surface (a class other than labels.SKY,
and for a return a hit whose class is at least 0) and the two distances differ by at most TIE_TOL_M; everywhere else it
keeps the flat run's. Depth and ranges always come from the flat run.

TIE_TOL_M is 1 cm. The tie inset moves a face by at most 3 x labels.TIE_STEP_M = 0.6 mm (the panel inset by 0.5 mm),
which changes the distance of a first surface by at most 0.6 mm divided by the cosine of the incidence: 7.5 mm at the
drop-out cut-off (cos 0.08) of every LiDAR but the browser's 2D preset, and 12 mm at that preset's cut-off (cos 0.05). A
coplanar face seen within 3.4 deg of grazing, a camera pixel beyond 86.6 deg or a return of the browser's 2D LiDAR
between 86.6 and 87.1 deg, therefore keeps the flat run's label. On the four colour runs of M4, 99.2 % of the pixels
whose element differed between the two stages lay within 1 cm (the M4 workspace's kept/label_copy_check.py, 11 Dec
2026). Beyond it the two runs see different surfaces, at an edge that the inset moved or against the sky, and the flat
run's label belongs to the surface whose depth the data carry.

Interface: TIE_TOL_M; image_mask(depth_f, depth_t, cls_f, cls_t) -> bool array; merge_image(cls_f, inst_f, depth_f,
cls_t, inst_t, depth_t) -> {"cls", "inst", "relabelled"}; return_mask(flat, tie) -> bool (K,); merge_returns(flat, tie)
-> (arrays, relabelled). The images are the browser's encodings (encode.encode_semantic's uint8 class codes and
encode.encode_instance's uint16 instance values) with the passes' depths; a sweep holds lidar_model.RETURN_ARRAYS in
beam order. ValueError for images of other shapes and for sweeps that do not hold the same beams in the same order.

It imports numpy, labels and lidar_model and writes nothing.
"""
from __future__ import annotations

import numpy as np

import labels
import lidar_model

TIE_TOL_M = 0.01


def _same_shapes(*arrays) -> None:
    shapes = {np.asarray(a).shape for a in arrays}
    if len(shapes) != 1:
        raise ValueError(f"the flat and tie images have other shapes: {sorted(shapes)}")


def image_mask(depth_f, depth_t, cls_f, cls_t) -> np.ndarray:
    """True where both passes see a labelled surface (a finite depth above 0 and a class other than labels.SKY) whose
    depths differ by at most TIE_TOL_M. ValueError for arrays of other shapes."""
    _same_shapes(depth_f, depth_t, cls_f, cls_t)
    df, dt = np.asarray(depth_f, np.float64), np.asarray(depth_t, np.float64)
    seen = (np.isfinite(df) & np.isfinite(dt) & (df > 0) & (dt > 0)
            & (np.asarray(cls_f) != labels.SKY) & (np.asarray(cls_t) != labels.SKY))
    with np.errstate(invalid="ignore"):
        close = np.abs(df - dt) <= TIE_TOL_M
    return seen & close


def merge_image(cls_f, inst_f, depth_f, cls_t, inst_t, depth_t) -> dict:
    """{"cls", "inst", "relabelled"}: the tie pass's class and instance where image_mask holds, the flat pass's
    elsewhere, in the flat images' dtypes, and relabelled (bool) where the result differs from the flat pass's labels.
    The depth stays the flat pass's and is not returned. ValueError for arrays of other shapes."""
    _same_shapes(cls_f, inst_f, depth_f, cls_t, inst_t, depth_t)
    mask = image_mask(depth_f, depth_t, cls_f, cls_t)
    cf, jf = np.asarray(cls_f), np.asarray(inst_f)
    cls = np.where(mask, np.asarray(cls_t), cf).astype(cf.dtype)
    inst = np.where(mask, np.asarray(inst_t), jf).astype(jf.dtype)
    return {"cls": cls, "inst": inst, "relabelled": (cls != cf) | (inst != jf)}


def _paired(flat: dict, tie: dict) -> None:
    n = {len(np.asarray(flat[k])) for k in lidar_model.RETURN_ARRAYS} | {
        len(np.asarray(tie[k])) for k in lidar_model.RETURN_ARRAYS}
    if len(n) != 1:
        raise ValueError(f"the flat and tie sweeps do not hold the same beams: lengths {sorted(n)}")
    for k in ("channel", "column"):
        if not np.array_equal(np.asarray(flat[k]), np.asarray(tie[k])):
            raise ValueError(f"the flat and tie sweeps do not hold the same beams in the same order ({k} differs)")


def return_mask(flat: dict, tie: dict) -> np.ndarray:
    """True for the beams that both sweeps hit with a class of at least 0 other than labels.SKY (a prim with a class)
    and whose ranges differ by at most TIE_TOL_M. ValueError when the sweeps do not hold the same beams in the same
    order (their lengths, channels and columns)."""
    _paired(flat, tie)
    cf, ct = np.asarray(flat["cls"], np.int64), np.asarray(tie["cls"], np.int64)
    seen = (np.asarray(flat["hit"], bool) & np.asarray(tie["hit"], bool) & (cf >= 0) & (ct >= 0)
            & (cf != labels.SKY) & (ct != labels.SKY))
    with np.errstate(invalid="ignore"):
        close = np.abs(np.asarray(flat["ranges"], np.float64) - np.asarray(tie["ranges"], np.float64)) <= TIE_TOL_M
    return seen & close


def merge_returns(flat: dict, tie: dict) -> tuple[dict, np.ndarray]:
    """(arrays, relabelled): lidar_model.RETURN_ARRAYS of the flat sweep, each a copy in its own dtype, with element and
    cls taken from the tie sweep where return_mask holds, and relabelled (bool (K,)) where element or cls differs from
    the flat sweep's. ValueError when the sweeps do not hold the same beams in the same order."""
    mask = return_mask(flat, tie)
    out = {k: np.array(flat[k], copy=True) for k in lidar_model.RETURN_ARRAYS}
    for k in ("element", "cls"):
        out[k] = np.where(mask, np.asarray(tie[k]), out[k]).astype(np.asarray(flat[k]).dtype)
    relabelled = ((out["element"] != np.asarray(flat["element"])) | (out["cls"] != np.asarray(flat["cls"])))
    return out, relabelled
