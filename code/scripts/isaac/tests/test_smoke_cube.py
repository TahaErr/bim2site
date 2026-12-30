"""Task 9: the pass and fail logic of the smoke test (smoke_cube), on synthetic captures, without Isaac.

The checks and verdicts take capture dicts or class code arrays as isaac_app.capture and encode.encode_semantic give
them; the authoring of check 7 runs on usd-core stages.
"""
import os

import numpy as np
import pytest

import labels
import smoke_cube as S

H, W = 1080, 1920
COLUMN_BOX = (slice(489, 591), slice(909, 1011))      # rows 489-590 by columns 909-1010
BEAM_BOX = (slice(283, 400), slice(1658, 1834))       # rows 283-399 by columns 1658-1833, as runs 1 and 2 gave


def synthetic_capture(column=COLUMN_BOX, beam=BEAM_BOX, int_keys=False, sem_column=None):
    """A capture of the smoke scene as isaac_app.capture returns it: the centre box (semantic id 3 "column", instance
    id 2 /World/CentreBox, rgb (235, 234, 233)) at column and the side box (semantic id 2 "beam", instance id 3
    /World/SideBox) at beam, both at depth 9.5 m, on background (ids 0, depth inf, rgb 0). idToLabels keys are
    strings, or ints with int_keys; sem_column replaces the column's semantic entry."""
    key = int if int_keys else str
    sem, inst = np.zeros((H, W), np.uint32), np.zeros((H, W), np.uint32)
    depth = np.full((H, W), np.inf, np.float32)
    rgba = np.zeros((H, W, 4), np.uint8)
    rgba[..., 3] = 255
    for box, sem_id, inst_id, rgb in ((column, 3, 2, (235, 234, 233)), (beam, 2, 3, (200, 199, 197))):
        sem[box], inst[box], depth[box], rgba[box] = sem_id, inst_id, 9.5, (*rgb, 255)
    sem_map = {key(0): {"class": "BACKGROUND"}, key(1): {"class": "UNLABELLED"}, key(2): {"class": "beam"},
               key(3): {"class": "column"} if sem_column is None else sem_column}
    inst_map = {key(0): "BACKGROUND", key(1): "UNLABELLED", key(2): "/World/CentreBox", key(3): "/World/SideBox"}
    return {"rgba": rgba, "sem": (sem, sem_map), "inst": (inst, inst_map), "depth": depth}


def scene_checks(cap):
    return S.check_scene(cap, *S.classes(cap))


def codes_with(winner, box=COLUMN_BOX):
    """Class codes of a frame: winner's code over box, sky elsewhere."""
    codes = np.full((H, W), labels.SKY, np.uint8)
    codes[box] = labels.CODE[winner]
    return codes


def test_mask_pixels_is_the_size_of_the_check_1_mask():
    assert S.MASK_PIXELS == len(range(489, 591)) * len(range(909, 1011))
    assert (S.ROWS, S.COLS) == COLUMN_BOX and S.RING_PIXELS == 104 * 104 - 102 * 102


def test_checks_1_and_7_require_mask_pixels(monkeypatch):
    monkeypatch.setattr(S, "MASK_PIXELS", S.MASK_PIXELS + 1)     # a mask size that ROWS by COLS cannot hold
    assert not scene_checks(synthetic_capture())[1][0]
    assert not S.tie_verdict(codes_with("slab"), codes_with("slab"), 0.0001)[0]
    assert not S.control_verdict(codes_with("column"), codes_with("column"), 0.0001)[0]


def test_the_exact_scene_passes_checks_1_to_5():
    checks = scene_checks(synthetic_capture())
    assert {n: ok for n, (ok, _) in checks.items()} == {1: True, 2: True, 3: True, 4: True, 5: True}
    assert checks[1][1] == {"pixels": S.MASK_PIXELS, "rows": [489, 590], "columns": [909, 1010]}
    assert checks[4][1] == {"ids": [2, 3], "prims": ["/World/CentreBox", "/World/SideBox"]}


def test_a_mask_one_column_wider_fails():
    ok, detail = scene_checks(synthetic_capture(column=(slice(489, 591), slice(909, 1012))))[1]
    assert not ok and detail == {"pixels": 102 * 103, "rows": [489, 590], "columns": [909, 1011]}


def test_a_beam_at_the_wrong_pixel_fails():
    mirrored = (BEAM_BOX[0], slice(W - 1834, W - 1658))    # the side box mirrored left to right
    ok, detail = scene_checks(synthetic_capture(beam=mirrored))[3]
    assert not ok and detail["class"] == "sky" and detail["columns"] == [86, 261]


def test_integer_id_to_labels_keys_pass():
    assert all(ok for ok, _ in scene_checks(synthetic_capture(int_keys=True)).values())


def test_a_refused_semantic_map_fails_with_its_text():
    cap = synthetic_capture(sem_column={"class": "column,beam"})
    codes, refusal = S.classes(cap)
    assert codes is None and "joins several labels" in refusal
    checks = S.check_scene(cap, codes, refusal)
    assert all(checks[n] == (False, {"encode_semantic": refusal}) for n in (1, 2, 3))
    assert checks[4][0] and checks[5][0]                  # instance and background do not need the class codes


def test_the_tie_verdict():
    slab = codes_with("slab")
    ok, detail = S.tie_verdict(slab, slab.copy(), 0.0001)
    assert ok and detail == {"equal": True, "slab_pixels": S.MASK_PIXELS, "column_pixels": 0, "separation_m": 0.0001}
    for at in ((489, 909), (0, 0)):                       # one column pixel, in the mask or anywhere in the frame
        one = slab.copy()
        one[at] = labels.CODE["column"]
        assert not S.tie_verdict(one, one.copy(), 0.0001)[0]
    assert S.tie_verdict(codes_with("column"), slab, 0.0001)[1]["equal"] is False
    assert not S.tie_verdict(codes_with("column"), slab, 0.0001)[0]          # two captures that differ


def test_the_control_verdict():
    column = codes_with("column")
    ok, detail = S.control_verdict(column, column.copy(), 0.0001)
    assert ok and detail == {"equal": True, "column_pixels": S.MASK_PIXELS, "slab_pixels": 0, "separation_m": 0.0001}
    for at in ((590, 1010), (1079, 1919)):                # one slab pixel, in the mask or anywhere in the frame
        one = column.copy()
        one[at] = labels.CODE["slab"]
        assert not S.control_verdict(one, one.copy(), 0.0001)[0]
    assert not S.control_verdict(codes_with("slab"), column, 0.0001)[0]


def test_check_8_passes_for_a_clean_ring():
    ok, detail = S.check_ring(synthetic_capture()["rgba"])
    assert ok and detail == {"ring_pixels": S.RING_PIXELS, "differ": 0, "distinct_values": 1,
                             "background_rgb": [0, 0, 0]}


@pytest.mark.parametrize("at", [(488, 960), (591, 908), (540, 1011), (488, 1011)])
def test_check_8_fails_when_one_ring_pixel_differs(at):
    rgba = synthetic_capture()["rgba"]
    rgba[at] = (0, 0, 1, 255)
    ok, detail = S.check_ring(rgba)
    assert not ok and (detail["differ"], detail["distinct_values"]) == (1, 2)


def test_check_8_reads_only_the_ring():
    rgba = synthetic_capture()["rgba"]
    rgba[489, 909] = rgba[487, 960] = (9, 9, 9, 255)      # the mask's first pixel, and a pixel two rows out
    rgba[S.RING_ROWS, S.RING_COLS, 3] = 0                 # alpha is not part of the rgb
    assert S.check_ring(rgba)[0]
    mask = S.ring_mask((H, W))
    assert mask.sum() == S.RING_PIXELS and not mask[S.ROWS, S.COLS].any()
    assert mask[488, 908:1012].all() and mask[591, 908:1012].all() and mask[488:592, 908].all()
    assert mask[488:592, 1011].all()


def test_box_triangles_wind_every_face_outward():
    centre = np.array(S.CENTRE_BOX[1])
    points, normals = S.box_triangles(centre, S.BOX_SIZE_M)
    tri, n = points.reshape(12, 3, 3), normals.reshape(12, 3, 3)
    assert (n == n[:, :1]).all()                          # one normal per triangle
    face_normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert (np.einsum("ij,ij->i", face_normal, n[:, 0]) > 0).all()             # counter-clockwise seen from outside
    assert (np.einsum("ij,ij->i", tri.mean(axis=1) - centre, n[:, 0]) > 0).all()   # the normal points away
    assert sorted(map(tuple, n[:, 0].tolist())) == sorted(map(tuple, np.repeat(np.vstack([-np.eye(3), np.eye(3)]),
                                                                              2, axis=0).tolist()))
    assert np.allclose(points.min(axis=0), centre - 0.5) and np.allclose(points.max(axis=0), centre + 0.5)


def usd_scene():
    """A usd-core stage with the smoke scene's material and centre box, as run() authors them: (stage, material,
    points, normals)."""
    from pxr import Usd
    import scene_usd
    stage = Usd.Stage.CreateInMemory()
    material = scene_usd._preview_surface(stage, *scene_usd.CONCRETE)
    points, normals = S.box_triangles(S.CENTRE_BOX[1], S.BOX_SIZE_M)
    scene_usd._triangle_mesh(stage, S.CENTRE_BOX[0], points, normals, material, S.CENTRE_BOX[2])
    return stage, material, points, normals


def mesh_points(stage, path):
    from pxr import UsdGeom
    return np.array(UsdGeom.Mesh(stage.GetPrimAtPath(path)).GetPointsAttr().Get(), dtype=np.float64)


def test_the_tie_and_the_control_scenes():
    stage, material, points, normals = usd_scene()
    front = np.all(normals == (-1.0, 0.0, 0.0), axis=1)
    moved = np.float32(9.5 + S.TIE_INSET_M)
    separation = S.author_tie(stage, material, points, normals)
    assert (mesh_points(stage, S.QUAD[0])[:, 0] == 9.5).all()                 # the quad on the box's front face
    assert (mesh_points(stage, S.CENTRE_BOX[0])[front][:, 0] == moved).all()  # the box's front face 0.1 mm behind
    assert separation == float(moved) - 9.5 and 0 < separation < 0.0001975
    separation = S.author_control(stage, material, points, normals)
    assert np.array_equal(mesh_points(stage, S.CENTRE_BOX[0]), points.astype(np.float32))   # the box as it was
    assert (mesh_points(stage, S.QUAD[0])[:, 0] == moved).all()               # the quad 0.1 mm into the box
    assert separation == float(moved) - 9.5


def written_prims(stage, author, *args):
    """The prims that author(stage, *args) writes, in the order of the Usd.Notice.ObjectsChanged notices it sends: the
    prim path of each resynced or changed path, consecutive repeats dropped."""
    from pxr import Tf, Usd
    order = []

    def record(notice, _):
        for path in [*notice.GetResyncedPaths(), *notice.GetChangedInfoOnlyPaths()]:
            prim = str(path.GetPrimPath())
            if not order or order[-1] != prim:
                order.append(prim)

    listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged, record, stage)
    try:
        author(stage, *args)
    finally:
        listener.Revoke()
    return order


def test_both_steps_of_check_7_write_the_quad_first_and_the_box_last():
    stage, material, points, normals = usd_scene()
    quad_then_box = [S.QUAD[0], S.CENTRE_BOX[0]]          # in both steps: the quad first, the box last
    assert written_prims(stage, S.author_tie, material, points, normals) == quad_then_box
    assert written_prims(stage, S.author_control, material, points, normals) == quad_then_box


def class_capture(name):
    """A capture whose semantic annotator gives the class name over the check 1 mask and BACKGROUND elsewhere."""
    sem = np.zeros((H, W), np.uint32)
    sem[COLUMN_BOX] = 2
    return {"sem": (sem, {"0": {"class": "BACKGROUND"}, "2": {"class": name}})}


def test_check_tie_reads_the_settings_and_times_each_capture_through_isaac_app(monkeypatch):
    stage, material, points, normals = usd_scene()
    made = [class_capture(name) for name in ("slab", "slab", "column", "column")]
    calls, caps = [], iter(made)
    monkeypatch.setattr(S.isaac_app, "require_render_settings", lambda rp: calls.append(("settings", rp)))
    monkeypatch.setattr(S.isaac_app, "capture", lambda annotators: calls.append("capture") or next(caps))
    monkeypatch.setattr(S.isaac_app, "seconds", lambda began: 0.25)
    timings = {}
    (ok, detail), last = S.check_tie(stage, "product", {}, material, points, normals, timings)
    assert ok and detail["tie"]["pass"] and detail["control"]["pass"]
    assert last is made[3]                                                # the control's second capture
    assert calls == [("settings", "product"), "capture"] * 4              # the settings before every capture
    assert timings == {"tie_captures_s": [0.25, 0.25], "control_captures_s": [0.25, 0.25]}


def test_smoke_cube_prints_through_isaac_app(monkeypatch):
    said = []
    monkeypatch.setattr(S.isaac_app, "say", said.append)
    S.say_check(8, False, {"ring_pixels": 412, "differ": 1})
    assert said == ['CHECK 8 FAIL anti-aliasing off: {"ring_pixels": 412, "differ": 1}']
    assert not hasattr(S, "say") and not hasattr(S, "seconds")       # isaac_app's helpers, no copies of them


def test_authoring_a_mesh_again_records_its_normals():
    from pxr import Tf, Usd, UsdGeom
    import inset
    stage, material, points, normals = usd_scene()
    changed = []
    listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged,
                                  lambda notice, _: changed.extend(map(str, notice.GetChangedInfoOnlyPaths())), stage)
    S.author_again(stage, S.CENTRE_BOX[0], inset.inset_vertices(points, normals, S.TIE_INSET_M), normals, material,
                   S.CENTRE_BOX[2])
    del listener
    assert "/World/CentreBox.points" in changed and "/World/CentreBox.normals" in changed
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(S.CENTRE_BOX[0]))
    assert np.array_equal(np.array(mesh.GetNormalsAttr().Get()), normals.astype(np.float32))
    assert mesh.GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying


def test_folder_size_counts_what_it_cannot_read(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.bin").write_bytes(b"12345")
    (tmp_path / "b.bin").write_bytes(b"123")
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "y.bin").write_bytes(b"1")
    assert S.folder_size(str(tmp_path)) == (9, 0)
    real_scandir, real_lstat = os.scandir, os.lstat

    def scandir(path):                                    # the folder c cannot be listed
        if os.path.basename(os.fspath(path)) == "c":
            raise PermissionError(13, "denied", os.fspath(path))
        return real_scandir(path)

    def lstat(path, *args, **kwargs):                     # the file b.bin cannot be statted
        if os.path.basename(os.fspath(path)) == "b.bin":
            raise PermissionError(13, "denied", os.fspath(path))
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", scandir)
    monkeypatch.setattr(os, "lstat", lstat)
    assert S.folder_size(str(tmp_path)) == (5, 2)
    assert S.folder_size(str(tmp_path / "none")) == (None, 0)
