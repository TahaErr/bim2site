"""M4 addendum (12 Dec 2026): the tie rule (tie_rule.py), the labels of the camera, the D455 and the LiDARs on
coplanar faces in the browser's order, with depth and ranges from the flat pass."""
import numpy as np
import pytest

import labels as L
import lidar_model
import tie_rule as TR
from conftest import import_closure, loaded_on_import

SKY = L.SKY
SLAB, BEAM, WALL = L.CODE["slab"], L.CODE["beam"], L.CODE["wall"]


def images():
    """A flat pass and a tie pass of a 3 x 4 image (float32 depths, as the passes store them). Row 0: a coplanar pixel
    (the flat pass's beam, the tie pass's slab, 0.4 mm apart), an equal pixel, a pixel whose surfaces lie 2 cm apart
    (an edge that the inset moved) and the sky in both. Row 1: the sky in the tie pass alone, an unlabelled surface in
    the tie pass, a surface without depth in the flat pass and a coplanar pixel 9.5 mm apart, inside the tolerance.
    Row 2: an unlabelled surface (the sky's code at a finite depth) in the flat pass against a labelled one 0.4 mm
    away in the tie pass, two beams of one class but another instance 0.2 mm apart (a tie of two faces of one tier),
    a negative depth in the tie pass and NaN depths in both."""
    cls_f = np.array([[BEAM, WALL, BEAM, SKY], [BEAM, BEAM, BEAM, BEAM], [SKY, BEAM, WALL, WALL]], np.uint8)
    inst_f = np.array([[7, 3, 7, 0], [7, 7, 7, 7], [0, 7, 3, 3]], np.uint16)
    depth_f = np.array([[2.0, 3.0, 2.0, np.inf], [4.0, 4.0, 0.0, 5.0], [4.0, 2.0, 3.0, np.nan]], np.float32)
    cls_t = np.array([[SLAB, WALL, SLAB, SKY], [SKY, SKY, SLAB, SLAB], [SLAB, BEAM, SLAB, SLAB]], np.uint8)
    inst_t = np.array([[2, 3, 2, 0], [0, 0, 2, 2], [2, 9, 2, 2]], np.uint16)
    depth_t = np.array([[2.0004, 3.0, 2.02, np.inf], [np.inf, 4.0, 0.0, 5.0095], [4.0004, 2.0002, -3.0, np.nan]],
                       np.float32)
    return cls_f, inst_f, depth_f, cls_t, inst_t, depth_t


def test_tolerance_and_its_reason():
    """The tie inset's largest move of a face (3 x labels.TIE_STEP_M = 0.6 mm), seen along a ray at a LiDAR's drop-out
    cut-off, stays inside the tolerance for every LiDAR but the browser's 2D preset, whose cut-off 0.05 allows 12 mm."""
    assert TR.TIE_TOL_M == 0.01
    move = 3 * L.TIE_STEP_M
    assert move == pytest.approx(0.0006)
    cut = {name: float(lidar_model.load(name)["dropout_cos"])
           for name in ("vlp16", "lms111", "os0_32", "ugv_3d", "ugv_2d", "drone_3d")}
    assert {name for name, c in cut.items() if move / c <= TR.TIE_TOL_M} == {"vlp16", "lms111", "os0_32", "ugv_3d",
                                                                            "drone_3d"}
    assert move / cut["vlp16"] == pytest.approx(0.0075) and move / cut["ugv_2d"] == pytest.approx(0.012)


def test_image_takes_the_tie_label_on_coplanar_faces():
    cls_f, inst_f, depth_f, cls_t, inst_t, depth_t = images()
    got = TR.merge_image(cls_f, inst_f, depth_f, cls_t, inst_t, depth_t)
    assert got["cls"].dtype == np.uint8 and got["inst"].dtype == np.uint16 and got["relabelled"].dtype == bool
    # coplanar 0.4 mm and 9.5 mm apart: the tie pass's slab; two beams 0.2 mm apart: the tie pass's beam, another
    # instance of the same class; every other pixel keeps the flat pass's label
    want_cls = np.array([[SLAB, WALL, BEAM, SKY], [BEAM, BEAM, BEAM, SLAB], [SKY, BEAM, WALL, WALL]], np.uint8)
    want_inst = np.array([[2, 3, 7, 0], [7, 7, 7, 2], [0, 9, 3, 3]], np.uint16)
    assert np.array_equal(got["cls"], want_cls) and np.array_equal(got["inst"], want_inst)
    assert np.array_equal(got["relabelled"], np.array([[True, False, False, False], [False, False, False, True],
                                                       [False, True, False, False]]))


def test_image_mask_needs_a_labelled_surface_in_both():
    cls_f, inst_f, depth_f, cls_t, inst_t, depth_t = images()
    mask = TR.image_mask(depth_f, depth_t, cls_f, cls_t)
    assert np.array_equal(mask, np.array([[True, True, False, False], [False, False, False, True],
                                          [False, True, False, False]]))


def test_image_never_changes_the_sky_or_the_depth():
    cls_f, inst_f, depth_f, cls_t, inst_t, depth_t = images()
    before = depth_f.copy()
    got = TR.merge_image(cls_f, inst_f, depth_f, cls_t, inst_t, depth_t)
    assert np.array_equal((got["cls"] == SKY), (cls_f == SKY))
    assert depth_f.tobytes() == before.tobytes() and "depth" not in got


def test_image_at_the_tolerance():
    """Depths exactly TIE_TOL_M apart (0.01 and 0.02 in float64, an exact difference) count as one surface, a hair
    more as two."""
    cls = np.full((1, 2), BEAM, np.uint8)
    flat = np.array([[0.01, 0.01]])
    tie = np.array([[0.02, 0.0200001]])
    assert 0.02 - 0.01 == TR.TIE_TOL_M
    assert TR.image_mask(flat, tie, cls, cls).tolist() == [[True, False]]


def test_image_refuses_other_shapes():
    cls_f, inst_f, depth_f, cls_t, inst_t, depth_t = images()
    with pytest.raises(ValueError, match="shape"):
        TR.merge_image(cls_f, inst_f, depth_f, cls_t[:, :3], inst_t[:, :3], depth_t[:, :3])


def sweeps():
    """A flat and a tie sweep of seven beams in beam order: a coplanar return (beam against slab, 0.5 mm apart), an
    equal return, returns 3 cm apart, a miss in both, a hit in the flat sweep alone, a hit without a prim in the flat
    sweep and a hit without a prim in the tie sweep against a labelled flat hit at the same range."""
    n = 7
    ch, col = np.zeros(n, np.int32), np.arange(n, dtype=np.int32)
    hit_f = np.array([True, True, True, False, True, True, True])
    hit_t = np.array([True, True, True, False, False, True, True])
    r_f = np.where(hit_f, 5.0, np.nan)
    r_t = np.array([5.0005, 5.0, 5.03, np.nan, np.nan, 5.0, 5.0])
    flat = {"points": np.zeros((n, 3), np.float32), "ranges": r_f, "channel": ch, "column": col,
            "time_offset_s": np.zeros(n), "cos_incidence": np.where(hit_f, 0.5, np.nan),
            "element": np.array([40, 3, 40, -1, 40, -1, 3], np.int64),
            "cls": np.array([BEAM, WALL, BEAM, SKY, BEAM, -1, WALL], np.int32), "hit": hit_f}
    tie = dict(flat, ranges=r_t, hit=hit_t, element=np.array([12, 3, 12, -1, -1, 12, -1], np.int64),
               cls=np.array([SLAB, WALL, SLAB, SKY, SKY, SLAB, -1], np.int32))
    return flat, tie


def test_returns_take_the_tie_label_on_coplanar_faces():
    flat, tie = sweeps()
    merged, relabelled = TR.merge_returns(flat, tie)
    assert set(merged) == set(lidar_model.RETURN_ARRAYS)
    assert merged["element"].tolist() == [12, 3, 40, -1, 40, -1, 3]
    assert merged["cls"].tolist() == [SLAB, WALL, BEAM, SKY, BEAM, -1, WALL]
    assert relabelled.tolist() == [True, False, False, False, False, False, False]
    for k in lidar_model.RETURN_ARRAYS:                     # everything else is the flat sweep's, dtypes too
        if k not in ("element", "cls"):
            assert np.asarray(merged[k]).tobytes() == np.asarray(flat[k]).tobytes(), k
        assert np.asarray(merged[k]).dtype == np.asarray(flat[k]).dtype, k


def test_returns_at_the_tolerance():
    """Ranges exactly TIE_TOL_M apart (0.01 and 0.02 in float64, an exact difference) count as one surface, a hair
    more as two; 5.0 and 5.011 m as two."""
    flat, tie = sweeps()
    flat = dict(flat, ranges=np.array([0.01, 0.01, 5.0, np.nan, 5.0, 5.0, 5.0]))
    at = dict(tie, ranges=np.array([0.02, 0.0200001, 5.011, np.nan, np.nan, 5.0, 5.0]),
              cls=np.array([SLAB, WALL, SLAB, SKY, SKY, SLAB, SLAB], np.int32))
    assert TR.return_mask(flat, at).tolist() == [True, False, False, False, False, False, True]


def test_returns_refuse_unpaired_sweeps():
    flat, tie = sweeps()
    with pytest.raises(ValueError, match="beams"):
        TR.merge_returns(flat, dict(tie, column=tie["column"][::-1].copy()))
    with pytest.raises(ValueError, match="beams"):
        TR.merge_returns(flat, {k: np.asarray(v)[:5] for k, v in tie.items()})


def test_tie_rule_imports():
    """tie_rule imports numpy, labels and lidar_model of scripts/isaac, and no engine module."""
    assert {"tie_rule.py", "labels.py", "lidar_model.py"} <= import_closure("tie_rule.py")
    assert loaded_on_import("tie_rule", ["isaacsim", "omni", "carb", "pxr"]) == []
