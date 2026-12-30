"""M4 Task 15: the rule for frames that fail through a browser error (exceptions.py): a pixel is a hidden-surface pixel
when the surface that the browser labels there lies behind the first surface along the pixel's ray, and a failing
frame that passes every rule with those pixels set aside is an explained exception."""
import os

import numpy as np
import pytest

import camera
import compare as K
import encode
import exceptions as EX
import frame_ref
import labels
import paths as P
import raycast as R
from conftest import NEEDS_SCENE

POSE = {"x": 0.0, "y": 0.0, "z": 1.0, "h": 1.0, "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}
COLUMN, PANEL = labels.CODE["column"], labels.CODE["panel"]


def quad(x, half=1.0, z=1.0):
    """A square facing the camera (the plane x = x), 2 half wide, centred on the optical axis."""
    a, b, c, d = (x, -half, z - half), (x, half, z - half), (x, half, z + half), (x, -half, z + half)
    return np.array([[a, b, c], [a, c, d]], float)


def two_faces(gap=0.00095):
    """Column 7's face at 5 m and, gap nearer, a panel of host 8 (the M2 exception's geometry in small)."""
    return R.SceneMeshes.from_groups([(7, COLUMN, quad(5.0)), (8, PANEL, quad(5.0 - gap))], [{"floor_top": 0.0}], [])


def centre_mask(n=5):
    h, w = camera.INTRINSICS["height"], camera.INTRINSICS["width"]
    m = np.zeros((h, w), bool)
    m[h // 2 - n:h // 2 + n, w // 2 - n:w // 2 + n] = True
    return m


def labels_of(cls, inst_value):
    h, w = camera.INTRINSICS["height"], camera.INTRINSICS["width"]
    return np.full((h, w), cls, np.uint8), np.full((h, w), inst_value, np.uint16)


def test_synthetic_hidden_surface():
    sem, inst = labels_of(COLUMN, 7 + 1)                  # the browser labels the farther column body
    hidden = EX.hidden_pixels(POSE, sem, inst, centre_mask(), two_faces())
    assert hidden.sum() == centre_mask().sum() and not hidden[~centre_mask()].any()


def test_not_hidden_when_nearer_or_missed():
    m = centre_mask()
    sem, inst = labels_of(PANEL, 8 + 1)                   # the nearer panel: what Isaac sees too
    assert not EX.hidden_pixels(POSE, sem, inst, m, two_faces()).any()
    sem, inst = labels_of(COLUMN, 99 + 1)                 # an element with no geometry: missed
    assert not EX.hidden_pixels(POSE, sem, inst, m, two_faces()).any()
    for cls, value in ((labels.CODE["ground"], 0), (labels.SKY, 0)):
        sem, inst = labels_of(cls, value)
        assert not EX.hidden_pixels(POSE, sem, inst, m, two_faces()).any()
    sem, inst = labels_of(COLUMN, 7 + 1)
    near = two_faces(gap=0.00005)                         # 0.05 mm apart: within TOL_M
    assert not EX.hidden_pixels(POSE, sem, inst, m, near).any()


def test_explain_recounts():
    h, w = 20, 30
    codes = np.ones((h, w), np.uint8)                     # kept and equal
    codes[0, :] = 0                                       # left out
    codes[1:3, :10] = 4                                   # 20 cross-tier ties
    kept = codes != 0
    aligned = np.zeros((h, w), bool)
    stats = {"kept": int(kept.sum()), "width": w, "other": 0, "cross_tier": 20, "depth_within_3mm": 1.0,
             "alignment": 0, "tie": 20, "offset": 0, "far": 0, "class_error": 0, "boundary": 0}
    stats["other_share"], stats["cross_tier_share"] = 0.0, 20 / stats["kept"]
    result = {"codes": codes, "kept": kept, "aligned": aligned, "stats": stats}
    hidden = np.zeros((h, w), bool)
    hidden[1:3, :9] = True                                # 18 of the 20 ties hidden: 2 left, 2 / 550 > 0.05 %
    ex = EX.explain(result, hidden)
    assert ex["set_aside"] == 18 and not ex["passes_after"] and not ex["explained"]
    assert ex["categories_after"]["tie, cross tier"] == 2
    hidden[1:3, :10] = True
    ex = EX.explain(result, hidden)
    assert ex["passes_after"] and ex["explained"] and ex["categories_after"]["tie, cross tier"] == 0


M3_DATA = os.path.isdir(os.path.join(P.run_folder("encoded", "gercekci-v2", "carryover"), "c052_f0048"))


@NEEDS_SCENE
@pytest.mark.skipif(not M3_DATA, reason="the carryover renders of gercekci-v2 are missing")
def test_m2_frame_is_explained():
    frame_ref.confirm_base_dataset(os.path.join(P.DATASETS_DIR, "gercekci-v2"))
    _, content = K.read_frames_json(P.frames_json("gercekci-v2"))
    rec = next(r for r in content["frames"] if r["key"] == "c052_f0048")
    draw = encode.load_draw("gercekci-v2", rec["draw"], "carryover")
    ref = K.load_reference(rec)
    got = K.load_isaac(os.path.join(P.run_folder("encoded", "gercekci-v2", "carryover"), rec["key"]),
                       os.path.join(P.run_folder("raw", "gercekci-v2", "carryover"), rec["key"]), draw)
    details = EX.frame_details(ref, got, K._hosts_of(draw, {}))
    assert not K.frame_passes(details["stats"]) and details["stats"]["cross_tier"] == 2390
    meshes = R.SceneMeshes(os.path.join(P.SCENES_DIR, P.SCENE_ID), rec["scene_draw"])
    ties = details["kept"] & (details["codes"] == 4)
    hidden = EX.hidden_pixels(rec["pose"], ref["sem"], ref["inst"], EX.failing_mask(details), meshes)
    assert int((hidden & ties).sum()) >= 2389
    ex = EX.explain(details, hidden)
    assert ex["explained"] and ex["passes_after"]
