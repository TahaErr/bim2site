"""M5 Task 9: realistic people (people_var.py).

NVIDIA's characters are used unchanged: the people layer references a character at a sibling path of a browser
worker's figure Xform, places it with the item's transform and scale, poses it by a SkelAnimation without time samples
and labels its meshes "worker" with the item's value id + 1 by overrides; the box check runs on points skinned in
memory with usd-core's UsdSkel. The real characters are never opened here. The tests build a synthetic skinned figure
instead (write_character): a skeleton of pelvis, spine, head and four limbs and one skinned mesh of boxes around the
bones, in centimetres with Y up, facing +Z, in a T-pose, with a material whose shader names OmniPBR.mdl and a texture.
It is built from a browser worker's own sizes times K, so that its joints, scaled back by 1 / K, are the standing
joints' targets: the expected values come from figures.standing_joints and site_models.item_bounds, never from
people_var itself. draw_files writes a synthetic draw for the layer: a site layer with the M3 figures of its workers
and an inset and a flat stage that sublayer it.

Design 5.9's added gear (the Task 9 fix round 2): M3's helmet and vest are added as separate meshes of M5's own where a
model has none. Which parts a model gets is stated at intake (adds), as the controller's ruling names them, and never
read from the model's names; the tests state it for every figure (none for a figure that wears its helmet box). The
gear tests use a bare figure without the helmet box, with its head and shoulders moved so that the placement rules
show; their expected offsets come from the figure's own plan and figures.standing_joints.

The box tolerance is the user's 5 cm since 13 Dec 2026 (M5 Task 21; 1 mm before): a figure 3 cm out
fits unshrunk with its excess recorded, one more than 5 cm out at SHRINK's least falls back, and the figures that the
tests had placed against the former 1 mm (the deep belly, the head ahead of the added helmet) now lie past 5 cm.

Beyond the brief: CODE_FILES is the module's import closure, and fit_rate counts the browser workers of a plan draw.
"""
from __future__ import annotations

import hashlib
import math
import os
import re

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdSkel, Vt

import clutter
import figures as F
import jsnum
import m5_stages
import paths as P
import people_var as PV
import scene_usd as U
import shapes
import site_extra
import site_models as M
import site_usd as SU
from conftest import NEEDS_SCENE, import_closure
from meshes import Mesh

SEED, CLUTTER = 20261129, 1
SEEDS = {"geometry": SEED, "plywood": 1, "clutter": CLUTTER}
K = 1.05                                       # the synthetic figure's size against its worker's own sizes
CM = 100.0                                     # the synthetic file's units per metre (metersPerUnit 0.01)
R = site_extra.RATIOS
GAP = site_extra.CROWN_GAP
DRAW = "c000_d00"
SIDES = (("L", 1.0), ("R", -1.0))
# the synthetic skeleton: (joint, parent) in the order of its joints attribute
SKELETON = (("Pelvis", None), ("Spine", "Pelvis"), ("Head", "Spine"),
            ("L_UpArm", "Spine"), ("L_LoArm", "L_UpArm"), ("L_Wrist", "L_LoArm"),
            ("R_UpArm", "Spine"), ("R_LoArm", "R_UpArm"), ("R_Wrist", "R_LoArm"),
            ("L_UpLeg", "Pelvis"), ("L_LoLeg", "L_UpLeg"), ("L_Ankle", "L_LoLeg"), ("L_Ball", "L_Ankle"),
            ("R_UpLeg", "Pelvis"), ("R_LoLeg", "R_UpLeg"), ("R_Ankle", "R_LoLeg"), ("R_Ball", "R_Ankle"))
# the 12 triangles of a box by its corners, corner index 4 a + 2 b + c for the signs (a, b, c) of (u, v, z)
BOX_TRIANGLES = ((0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6),
                 (0, 6, 4), (1, 5, 7), (1, 7, 3))
GEOMETRY = {"points", "normals", "faceVertexCounts", "faceVertexIndices", "extent", "primvars:st",
            "primvars:skel:jointIndices", "primvars:skel:jointWeights", "primvars:skel:geomBindTransform"}


# ------------------------------------------------------------------------------------------- synthetic workers

def worker(i):
    """(item, side, floor_top) of a browser worker from clutter.build_item at a drawn world pose, id 12 + i."""
    r = jsnum.mulberry32(9100 + i)
    x, y = jsnum.uniform(r, -50, 50), jsnum.uniform(r, -50, 50)
    yaw, zb = jsnum.uniform(r, 0, 2 * math.pi), jsnum.uniform(r, -3, 20)
    item, side = clutter.build_item("worker", r, x, y, yaw, zb)
    return {**item, "id": 12 + i, "storey": 0}, side, zb


def figure_plan(sizes, belly=None, helmet=True, shift=None):
    """(joints {name: (u, v, z)}, boxes [(joint, centre, half sizes)], markers {name: (joint, point)}) of the synthetic
    figure of a worker's sizes in its item frame (m, facing +u), before K: the joints at the standing joints' heights
    and breadths with the arms along -+v (a T-pose), boxes about the bones bound to the bone's first joint, the foot's
    sole at z 0 and the helmet's top at H (box 3); the markers are the wrists, the ankles and the crown. belly adds a
    box on the spine from u -0.1 to belly; helmet False leaves the helmet out, so that the crown marker is the top;
    shift {joint: (du, dv, dz)} moves the joint and its descendants with their boxes and markers."""
    s_ = sizes["H"] - GAP
    leg_v = sizes["legGap"] / 2 + sizes["legW"] / 2
    arm_v = sizes["tW"] / 2 + sizes["aW"] / 2 + 0.012
    upper, fore = (R["shoulder"] - R["elbow"]) * s_, (R["elbow"] - R["wrist"]) * s_
    hip, knee, ankle, shoulder, chin = (R[k] * s_ for k in ("hip", "knee", "ankle", "shoulder", "chin"))
    at = {"Pelvis": (0.0, 0.0, hip), "Spine": (0.0, 0.0, 0.65 * s_), "Head": (0.0, 0.0, chin)}
    boxes = [("Pelvis", (0.0, 0.0, hip), (0.06, leg_v, 0.05)),
             ("Spine", (0.0, 0.0, (hip + shoulder) / 2), (0.08, 0.10, (shoulder - hip) / 2 - 0.01)),
             ("Head", (0.0, 0.0, (chin + s_) / 2), (0.07, 0.07, (s_ - chin) / 2))]
    if helmet:
        boxes.append(("Head", (0.0, 0.0, s_ + GAP / 2), (0.09, 0.09, GAP / 2)))       # the helmet, its top at H
    for lr, sg in SIDES:
        at[f"{lr}_UpArm"] = (0.0, sg * arm_v, shoulder)
        at[f"{lr}_LoArm"] = (0.0, sg * (arm_v + upper), shoulder)
        at[f"{lr}_Wrist"] = (0.0, sg * (arm_v + upper + fore), shoulder)
        at[f"{lr}_UpLeg"] = (0.0, sg * leg_v, hip)
        at[f"{lr}_LoLeg"] = (0.0, sg * leg_v, knee)
        at[f"{lr}_Ankle"] = (0.0, sg * leg_v, ankle)
        at[f"{lr}_Ball"] = (0.12, sg * leg_v, 0.02)
        boxes += [(f"{lr}_UpArm", (0.0, sg * (arm_v + upper / 2), shoulder), (0.02, upper / 2, 0.02)),
                  (f"{lr}_LoArm", (0.0, sg * (arm_v + upper + fore / 2), shoulder), (0.02, fore / 2, 0.02)),
                  (f"{lr}_UpLeg", (0.0, sg * leg_v, (hip + knee) / 2), (0.03, 0.03, (hip - knee) / 2)),
                  (f"{lr}_LoLeg", (0.0, sg * leg_v, (knee + ankle) / 2), (0.03, 0.03, (knee - ankle) / 2)),
                  (f"{lr}_Ankle", (0.035, sg * leg_v, ankle / 2), (0.115, 0.03, ankle / 2))]
    if belly is not None:
        boxes.append(("Spine", ((belly - 0.1) / 2, 0.0, 0.6 * s_), ((belly + 0.1) / 2, 0.1, 0.1)))
    markers = {"crown": ("Head", (0.0, 0.0, s_))}
    for lr, _ in SIDES:
        markers[f"wrist_{lr.lower()}"] = (f"{lr}_Wrist", at[f"{lr}_Wrist"])
        markers[f"ankle_{lr.lower()}"] = (f"{lr}_Ankle", at[f"{lr}_Ankle"])
    parent = dict(SKELETON)

    def under(joint, root) -> bool:
        while joint is not None:
            if joint == root:
                return True
            joint = parent[joint]
        return False

    for root, d in (shift or {}).items():
        def moved(joint, p, root=root, d=d):
            return tuple(np.add(p, d)) if under(joint, root) else p
        at = {joint: moved(joint, p) for joint, p in at.items()}
        boxes = [(joint, moved(joint, centre), half) for joint, centre, half in boxes]
        markers = {name: (joint, moved(joint, p)) for name, (joint, p) in markers.items()}
    return at, boxes, markers


def to_char(p, k):
    """An item-frame point (u, v, z) in m as the synthetic file's (X left, Y up, Z forward) in cm, times k."""
    u, v, z = p
    return (v * CM * k, z * CM * k, u * CM * k)


def box_corners(centre, half):
    return [tuple(c + s * h for c, s, h in zip(centre, signs, half))
            for signs in ((a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1))]


def write_character(root, name, sizes, *, k=K, belly=None, texture="textures/skin.png", write_texture=True,
                    helmet_mesh=False, helmet=True, shift=None, rename=None):
    """Write the synthetic figure (module docstring) of a worker's sizes as root/name/name.usda: rest and bind poses
    equal (translations only), every point bound with weight 1 to its box's joint, the skinned mesh Body/Mesh (and
    Body/Helmet holding the helmet with helmet_mesh), a material whose shader names OmniPBR.mdl and texture (written
    beside the layer with write_texture); helmet and shift as figure_plan takes them, rename {joint: name in the
    file}. Returns {"dir", "usd", "markers" {name: (mesh, point index)}, "joints"}."""
    assert helmet or not helmet_mesh
    folder = os.path.join(str(root), name)
    os.makedirs(os.path.join(folder, "textures"), exist_ok=True)
    if write_texture:
        with open(os.path.join(folder, texture), "wb") as f:
            f.write(b"\x89PNG synthetic texture")
    at, boxes, markers = figure_plan(sizes, belly, helmet, shift)
    tokens, index = [], {}
    for joint, parent in SKELETON:
        leaf = (rename or {}).get(joint, joint)
        tokens.append(leaf if parent is None else f"{tokens[index[parent]]}/{leaf}")
        index[joint] = len(tokens) - 1
    usd = os.path.join(folder, name + ".usda")
    stage = Usd.Stage.CreateNew(usd)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0 / CM)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, f"/{name}").GetPrim())
    UsdSkel.Root.Define(stage, f"/{name}/Body")
    skel = UsdSkel.Skeleton.Define(stage, f"/{name}/Body/Skeleton")
    skel.CreateJointsAttr(tokens)
    world = {joint: np.array(to_char(at[joint], k)) for joint, _ in SKELETON}
    skel.CreateBindTransformsAttr([Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(*world[j])) for j, _ in SKELETON])
    skel.CreateRestTransformsAttr([Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(*(world[j] - (world[p] if p else 0.0))))
                                   for j, p in SKELETON])
    meshes = {"Body/Mesh": ([], [], [])}                 # points, triangle corners, joint indices
    if helmet_mesh:
        meshes["Body/Helmet"] = ([], [], [])

    def add(mesh, joint, pts, triangles):
        points, corners, joints = meshes[mesh]
        first = len(points)
        points.extend(to_char(p, k) for p in pts)
        joints.extend([index[joint]] * len(pts))
        corners.extend(first + i for t in triangles for i in t)
        return first

    for n, (joint, centre, half) in enumerate(boxes):
        add("Body/Helmet" if helmet_mesh and n == 3 else "Body/Mesh", joint, box_corners(centre, half), BOX_TRIANGLES)
    marks = {}
    for marker, (joint, p) in markers.items():
        tri = [p, (p[0] + 5e-4, p[1], p[2]), (p[0], p[1], p[2] + 5e-4)]
        marks[marker] = ("Body/Mesh", add("Body/Mesh", joint, tri, [(0, 1, 2)]))
    material = UsdShade.Material.Define(stage, f"/{name}/Looks/Skin")
    shader = UsdShade.Shader.Define(stage, f"/{name}/Looks/Skin/Shader")
    shader.GetPrim().CreateAttribute("info:mdl:sourceAsset", Sdf.ValueTypeNames.Asset, False,
                                     Sdf.VariabilityUniform).Set(Sdf.AssetPath("OmniPBR.mdl"))
    shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture))
    for mesh, (points, corners, joints) in meshes.items():
        usd_mesh = UsdGeom.Mesh.Define(stage, f"/{name}/{mesh}")
        usd_mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in points]))
        usd_mesh.CreateFaceVertexCountsAttr([3] * (len(corners) // 3))
        usd_mesh.CreateFaceVertexIndicesAttr(corners)
        binding = UsdSkel.BindingAPI.Apply(usd_mesh.GetPrim())
        binding.CreateSkeletonRel().SetTargets([skel.GetPath()])
        binding.CreateJointIndicesPrimvar(False, 1).Set(joints)
        binding.CreateJointWeightsPrimvar(False, 1).Set([1.0] * len(joints))
        binding.CreateGeomBindTransformAttr(Gf.Matrix4d(1.0))
        UsdShade.MaterialBindingAPI.Apply(usd_mesh.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()
    return {"dir": folder, "usd": usd, "markers": marks, "joints": tokens}


def character_of(root, name, sizes, adds=(), **kw) -> dict:
    """intake of a synthetic figure written by write_character, with the gear that the layer adds stated (adds; none
    by default: the figure wears its helmet box)."""
    return PV.intake(write_character(root, name, sizes, **kw)["dir"], name, adds=adds)


def targets(item, side, pose=None):
    """(pose, standing joints) of a worker: standing_arms' arms, forced to pose when given."""
    pose_name, arms, _ = F.standing_arms(item, side, SEED, CLUTTER, pose=pose)
    return pose_name, F.standing_joints(pose_name, side.sizes, arms)


def listing(root) -> dict:
    """{path relative to root: sha256} of every file under root."""
    found = {}
    for folder, _, names in os.walk(str(root)):
        for name in names:
            path = os.path.join(folder, name)
            with open(path, "rb") as f:
                found[os.path.relpath(path, str(root))] = hashlib.sha256(f.read()).hexdigest()
    return found


# ------------------------------------------------------------------------------------------- synthetic draws

def draw_files(folder, cases) -> dict:
    """A synthetic draw for the people layer: folder/site/site.usda with the M3 figure of each (item, side, floor_top)
    of cases at site_usd.item_path (meshes <key>_v1 as site_usd writes them: world float32 points, faceVarying normals
    and st by shapes.to_world, labelled worker, cmp:host the item id, bound to SITE_LOOKS/<key>_v1, a material of the
    layer) and the inset and flat stages folder/<flavour>/stage.usda that sublayer it, the inset also holding a light.
    Returns built with the fields of m5_stages.load_built that the layer reads."""
    site_path = os.path.join(str(folder), "site", "site.usda")
    os.makedirs(os.path.dirname(site_path))
    stage = Usd.Stage.CreateNew(site_path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    for path in (SU.SITE_PATH, SU.GROUP_PATHS["browser"], SU.GROUP_PATHS["browser"] + "/worker"):
        UsdGeom.Xform.Define(stage, path)
    items, path_value = [], {}
    for item, side, zb in cases:
        path = SU.item_path("browser", "worker", item["id"])
        UsdGeom.Xform.Define(stage, path)
        names = []
        for model in F.figure(item, side, SEED, CLUTTER):
            world = shapes.to_world(model.mesh, side, zb)
            mesh = UsdGeom.Mesh.Define(stage, f"{path}/{model.key}_v1")
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(world.points)))
            mesh.CreateFaceVertexCountsAttr([3] * (len(world.points) // 3))
            mesh.CreateFaceVertexIndicesAttr(list(range(len(world.points))))
            mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(world.normals)))
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                    UsdGeom.Tokens.faceVarying).Set(
                Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(world.st)))
            U.apply_class_label(mesh.GetPrim(), "worker")
            mesh.GetPrim().CreateAttribute("cmp:host", Sdf.ValueTypeNames.Int).Set(item["id"])
            material = UsdShade.Material.Define(stage, f"{SU.SITE_LOOKS}/{model.key}_v1")
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
            mesh.GetPrim().CreateRelationship("material:binding", False).SetTargets([material.GetPath()])
            names.append(f"{path}/{model.key}_v1")
            path_value[names[-1]] = item["id"] + 1
        items.append({"id": item["id"], "group": "browser", "kind": "worker", "subkind": None, "storey": 0,
                      "cls": "worker", "obb": item["obb"], "z0": item["z0"], "z1": item["z1"],
                      "side": {"x": side.x, "y": side.y, "yaw": side.yaw}, "wear": 1, "meshes": names})
    stage.GetRootLayer().Save()
    content = {"draw": DRAW, "items": items, "path_value": path_value}
    built = {"dataset": "synthetic", "draw": DRAW, "folder": P.posix(str(folder)),
             "site": {"path": P.posix(os.path.join(str(folder), "site", "site.json")), "content": content,
                      "usd": P.posix(site_path)}}
    for flavour in ("inset", "flat"):
        path = os.path.join(str(folder), flavour, "stage.usda")
        os.makedirs(os.path.dirname(path))
        layer = Sdf.Layer.CreateNew(path)
        layer.subLayerPaths.append(P.posix(site_path))
        if flavour == "inset":
            for prim_path, type_name in (("/World/Lights", "Xform"), ("/World/Lights/Sun", "DistantLight")):
                spec = Sdf.CreatePrimInLayer(layer, prim_path)
                spec.specifier, spec.typeName = Sdf.SpecifierDef, type_name
        layer.Save()
        built[flavour] = {"usd": P.posix(path), "content": {"path_value": path_value}}
    return built


def composed(layer_path, stage_path):
    """An in-memory stage whose root layer sublayers the people layer over a stage, strongest first."""
    stage = Usd.Stage.CreateInMemory()
    for path in (layer_path, stage_path):
        stage.GetRootLayer().subLayerPaths.append(P.posix(str(path)))
    return stage


def skinned_world(stage, root_path) -> dict:
    """{mesh path: world points (n, 3) float64} of every skinned mesh under root_path, posed by usd-core's UsdSkel and
    taken to the world by its skeleton's local-to-world transform."""
    out = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
        if not prim.IsA(UsdSkel.Root):
            continue
        cache, root = UsdSkel.Cache(), UsdSkel.Root(prim)
        cache.Populate(root, Usd.PrimDefaultPredicate)
        for binding in cache.ComputeSkelBindings(root, Usd.PrimDefaultPredicate):
            skel = binding.GetSkeleton()
            xforms = cache.GetSkelQuery(skel).ComputeSkinningTransforms(Usd.TimeCode.Default())
            m = np.array(skel.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            for target in binding.GetSkinningTargets():
                points = UsdGeom.Mesh(target.GetPrim()).GetPointsAttr().Get()
                assert target.ComputeSkinnedPoints(xforms, points, Usd.TimeCode.Default())
                out[str(target.GetPrim().GetPath())] = np.asarray(points, np.float64) @ m[:3, :3] + m[3, :3]
    return out


def visible_meshes(stage) -> dict:
    """{path: (class labels, world points)} of every visible Mesh under /World/Site of a composed stage, the skinned
    ones posed by UsdSkel."""
    skinned = skinned_world(stage, SU.SITE_PATH)
    out = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(SU.SITE_PATH)):
        if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        path = str(prim.GetPath())
        points = skinned.get(path)
        if points is None:
            m = np.array(UsdGeom.Mesh(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), np.float64) @ m[:3, :3] + m[3, :3]
        out[path] = (tuple(U.class_label(prim)), points)
    return out


def semantic_marks(prim) -> list:
    """The semantic attributes and applied schemas of a prim (names starting with 'semantic' or 'Semantics')."""
    return ([a.GetName() for a in prim.GetAttributes() if a.GetName().lower().startswith("semantic")]
            + [s for s in prim.GetAppliedSchemas() if s.lower().startswith("semantics")])


def world_of(item_points, side, zb) -> np.ndarray:
    """shapes.to_world of item-frame points (float64 out of its float32)."""
    n = len(item_points)
    mesh = Mesh(np.asarray(item_points, np.float64), np.tile([0.0, 0.0, 1.0], (n, 1)), np.zeros((n, 2)))
    return np.asarray(shapes.to_world(mesh, side, zb).points, np.float64)


# ------------------------------------------------------------------------------------------- the brief's tests

def test_pose_reaches_the_joint_targets(tmp_path):
    # three workers, each with a synthetic figure of its own sizes times K; in each standing pose the wrist, ankle
    # and crown points skinned in memory lie within 2 mm of figures.standing_joints' targets (the reduced arms of
    # standing_arms), and the pose's rotations are unit quaternions, one per joint
    for i in range(3):
        item, side, _ = worker(i)
        info = write_character(tmp_path / "people", f"figure_{i}", side.sizes)
        character = PV.intake(info["dir"], f"figure_{i}", adds=())
        assert character["joints"] == info["joints"]
        for pose_name in F.STANDING_POSES:
            _, joints = targets(item, side, pose_name)
            posed = PV.pose(character, joints, M.item_bounds(side))
            for marker in ("wrist_l", "wrist_r", "ankle_l", "ankle_r", "crown"):
                mesh, index = info["markers"][marker]
                gap = np.linalg.norm(posed["points"][mesh][index] - np.array(joints[marker]))
                assert gap <= 0.002, (i, pose_name, marker, gap)
            rotations = np.array(posed["rotations"])
            assert rotations.shape == (len(character["joints"]), 4)
            assert np.allclose(np.linalg.norm(rotations, axis=1), 1.0, atol=1e-6)
            assert posed["scale"] == pytest.approx([1 / K] * 3, abs=1e-6)


def test_fitted_points_inside_the_box(tmp_path):
    # a slim figure fits as it is; a deep one fits with a depth scale below 1 within SHRINK: its belly lies 7 cm beyond
    # the box's front, past the user's 5 cm of 13 Dec 2026 (under the former 1 mm its belly lay at 1.06
    # times the box's front, 1.1 cm beyond it, which 5 cm now accepts unshrunk); for both every skinned point lies
    # within BOX_TOL_M of item_bounds, the helmet top and the soles within 1 mm of the box top and bottom (the pose's
    # height scale, not the tolerance), and the fit's transform takes the figure to the world as shapes.to_world takes
    # the item frame
    item, side, zb = worker(3)
    box = M.item_bounds(side)
    slim = character_of(tmp_path / "people", "slim", side.sizes)
    deep = character_of(tmp_path / "people", "deep", side.sizes, belly=box[1] + 0.07)
    for character, uniform in ((slim, True), (deep, False)):
        fit = PV.fit_item(item, side, SEEDS, [character])
        assert fit["model"] == character["name"] and fit["fallback"] is False
        assert fit["excess_m"] <= PV.BOX_TOL_M and P.json_bytes(fit)       # a record of JSON values
        fu, fv = fit["shrink"]
        assert PV.SHRINK[0] <= fu <= PV.SHRINK[1] and PV.SHRINK[0] <= fv <= PV.SHRINK[1]
        assert (fu, fv) == (1.0, 1.0) if uniform else fu < 1.0
        assert fit["scale"] == pytest.approx([fu / K, fv / K, 1 / K], abs=1e-6)
        pose_name, joints = targets(item, side)
        assert fit["pose"] == pose_name
        posed = PV.pose(character, joints, box, shrink=(fu, fv))
        points = np.concatenate(list(posed["points"].values()))
        assert M.box_excess(points, side) <= PV.BOX_TOL_M
        assert abs(points[:, 2].max() - box[5]) <= 0.001
        assert abs(points[:, 2].min() - box[4]) <= 0.001        # was >= box[4] - BOX_TOL_M, loose at 5 cm
        item_from_char = np.array(posed["item_from_character"])
        char_points = np.c_[points, np.ones(len(points))] @ np.linalg.inv(item_from_char)
        world = char_points @ np.array(fit["transform"])
        assert np.abs(world[:, :3] - world_of(points, side, zb)).max() <= 1e-4


def test_fallback_keeps_figure_in_both_stages(tmp_path):
    # Review Focus 5: a model that sticks out of its box at the least scale of SHRINK falls back; its item keeps M3's
    # figure, the fallback is recorded, and the people layer composes the same meshes and points into the inset and
    # the flat stage; the fitted item's figure is hidden and its character posed where the fit put it
    (a, a_side, a_zb), (b, b_side, b_zb) = cases = [worker(5), worker(6)]
    slim = character_of(tmp_path / "people", "slim", a_side.sizes)
    big = character_of(tmp_path / "people", "big", b_side.sizes, belly=0.5)
    fit_a = PV.fit_item(a, a_side, SEEDS, [slim])
    fit_b = PV.fit_item(b, b_side, SEEDS, [big])
    assert fit_a["fallback"] is False and fit_a["model"] == "slim"
    assert fit_b["fallback"] is True and fit_b["model"] is None and fit_b["scale"] is None
    assert fit_b["excess_m"] > PV.BOX_TOL_M and fit_b["tries"]
    assert {t["model"] for t in fit_b["tries"]} == {"big"} and fit_b["tries"][-1]["shrink"][0] == PV.SHRINK[0]
    built = draw_files(tmp_path / "draw", cases)
    out = tmp_path / "layers" / "people.usda"
    record = PV.write_layer(str(out), built, [fit_a, fit_b])
    assert P.json_bytes(fit_b) and P.json_bytes(record)
    a_path, b_path = (SU.item_path("browser", "worker", it["id"]) for it in (a, b))
    assert record["kept"] == [b["id"]] and record["hidden"] == [a_path]
    assert [p["item"] for p in record["people"]] == [a["id"]]
    inset, flat = (visible_meshes(composed(out, built[f]["usd"])) for f in ("inset", "flat"))
    assert sorted(inset) == sorted(flat)
    for path, (labels, points) in inset.items():
        assert flat[path][0] == labels and np.array_equal(flat[path][1], points), path
    site = visible_meshes(Usd.Stage.Open(built["site"]["usd"]))
    kept = sorted(p for p in inset if p.startswith(b_path + "/"))
    assert kept == sorted(p for p in site if p.startswith(b_path + "/")) and kept
    for path in kept:
        assert np.array_equal(inset[path][1], site[path][1]) and inset[path][0] == ("worker",)
    assert not any(p.startswith(a_path + "/") for p in inset)
    people = sorted(p for p in inset if p.startswith(fit_a["person"] + "/"))
    assert people == sorted(record["path_value"]) and people
    assert not any(p.startswith(fit_b["person"]) for p in inset)
    _, joints = targets(a, a_side)
    posed = PV.pose(slim, joints, M.item_bounds(a_side), shrink=tuple(fit_a["shrink"]))
    for path in people:
        rel = path[len(fit_a["person"] + "/" + PV.CHARACTER_NAME + "/"):]
        assert np.abs(inset[path][1] - world_of(posed["points"][rel], a_side, a_zb)).max() <= 1e-4


def test_labels_and_values(tmp_path):
    # two fitted workers, each character with two skinned meshes: every character mesh composed under the layer has
    # the class label "worker" alone and its path in the returned path_value with its item's id + 1, no ancestor
    # carries a semantic attribute or schema, and the layer labels nothing else
    cases = [worker(7), worker(8)]
    fits = []
    for i, (item, side, _) in enumerate(cases):
        character = character_of(tmp_path / "people", f"two_{i}", side.sizes, helmet_mesh=True)
        fits.append(PV.fit_item(item, side, SEEDS, [character]))
        assert fits[-1]["fallback"] is False
    built = draw_files(tmp_path / "draw", cases)
    out = tmp_path / "layers" / "people.usda"
    record = PV.write_layer(str(out), built, fits)
    stage = composed(out, built["inset"]["usd"])
    expected = {}
    for (item, _, _), fit in zip(cases, fits):
        meshes = [p for p in Usd.PrimRange(stage.GetPrimAtPath(fit["person"])) if p.IsA(UsdGeom.Mesh)]
        assert len(meshes) == 2
        for prim in meshes:
            assert U.class_label(prim) == ["worker"]
            expected[str(prim.GetPath())] = item["id"] + 1
            ancestor = prim.GetParent()
            while not ancestor.IsPseudoRoot():
                assert semantic_marks(ancestor) == [], (str(ancestor.GetPath()), semantic_marks(ancestor))
                ancestor = ancestor.GetParent()
    assert record["path_value"] == expected
    layer = Sdf.Layer.FindOrOpen(str(out))
    labelled = []
    layer.Traverse(Sdf.Path.absoluteRootPath,
                   lambda path: labelled.append(str(path.GetPrimPath())) if path.name == U.LABEL_ATTR else None)
    assert sorted(labelled) == sorted(expected)


def test_character_left_unchanged(tmp_path):
    # intake, fit_item and write_layer leave every file of the character with its sha256 and write nothing beside
    # the layer; the layer references the character's file and authors no geometry: no points, faces, normals or
    # skinning primvars, only the labels and the animation binding under the referenced prim; the animation holds no
    # time samples
    item, side, zb = worker(9)
    info = write_character(tmp_path / "people", "keep", side.sizes)
    before = listing(info["dir"])
    character = PV.intake(info["dir"], "keep", adds=())
    assert listing(info["dir"]) == before and P.json_bytes(character)
    texture = os.path.join(info["dir"], "textures", "skin.png")
    assert {path: entry["sha256"] for path, entry in character["files"].items()} == {
        P.posix(info["usd"]): before[os.path.basename(info["usd"])],
        P.posix(texture): before[os.path.join("textures", "skin.png")]}
    fit = PV.fit_item(item, side, SEEDS, [character])
    built = draw_files(tmp_path / "draw", [(item, side, zb)])
    out_dir = tmp_path / "layers"
    record = PV.write_layer(str(out_dir / "people.usda"), built, [fit])
    assert listing(info["dir"]) == before
    assert sorted(os.listdir(out_dir)) == ["people.usda"]
    with open(out_dir / "people.usda", "rb") as f:
        data = f.read()
    assert record["layer"]["sha256"] == hashlib.sha256(data).hexdigest() and b"\r\n" not in data
    layer = Sdf.Layer.FindOrOpen(str(out_dir / "people.usda"))
    assert list(layer.subLayerPaths) == []
    char_path = fit["person"] + "/" + PV.CHARACTER_NAME
    refs = layer.GetPrimAtPath(char_path).referenceList
    assert [r.assetPath for r in refs.prependedItems] == [P.posix(info["usd"])]
    properties = []
    layer.Traverse(Sdf.Path.absoluteRootPath,
                   lambda path: properties.append(path) if path.IsPropertyPath() else None)
    assert not {p.name for p in properties} & GEOMETRY
    under = {p.name for p in properties if str(p).startswith(char_path + "/")}
    assert under == {U.LABEL_ATTR, "skel:animationSource"}
    specs = []                                 # the layer defines the person, its character prim and animation only
    layer.Traverse(Sdf.Path.absoluteRootPath,
                   lambda path: specs.append(layer.GetPrimAtPath(path)) if path.IsPrimPath() else None)
    defined = {str(s.path): s.typeName for s in specs if s.specifier == Sdf.SpecifierDef}
    assert defined == {fit["person"]: "Xform", char_path: "", fit["person"] + "/" + PV.ANIMATION_NAME: "SkelAnimation"}
    assert {s.specifier for s in specs if str(s.path) not in defined} == {Sdf.SpecifierOver}
    anim = layer.GetPrimAtPath(fit["person"] + "/" + PV.ANIMATION_NAME)
    assert anim.typeName == "SkelAnimation"
    for name in ("joints", "translations", "rotations", "scales"):
        assert anim.attributes[name].default is not None and not layer.ListTimeSamplesForPath(
            anim.attributes[name].path)


def test_character_with_remote_reference_is_refused(tmp_path):
    # Review Focus 2: a character whose shader names an https texture, and one whose texture file is missing, are
    # refused by intake with the reference named, and nothing is written
    _, side, _ = worker(10)
    for name, texture, written in (("remote", "https://example.com/skin.png", False),
                                   ("missing", "textures/gone.png", False)):
        info = write_character(tmp_path / "people", name, side.sizes, texture=texture, write_texture=written)
        before = listing(tmp_path)
        with pytest.raises(ValueError, match=re.escape(texture)):
            PV.intake(info["dir"], name)
        assert listing(tmp_path) == before


def test_seeded_model_order(tmp_path):
    # the same seeds try the same model order, whatever the order of the characters given: a permutation of their
    # names drawn as the module docstring says (Fisher and Yates over the sorted names with jsnum.integer of
    # mulberry32(seed_for(seed_for(seed_for(seed_for(geometry, "m5_people"), clutter), item id), "order")), the tries
    # follow it, and other items or seeds give other orders
    cases = [worker(20 + i) for i in range(8)]
    names = ("alpha", "bravo", "charlie")
    chars = [character_of(tmp_path / "people", n, cases[0][1].sizes) for n in names]
    orders = set()
    for item, side, _ in cases:
        first = PV.fit_item(item, side, SEEDS, chars)
        again = PV.fit_item(item, side, SEEDS, list(reversed(chars)))
        assert first["order"] == again["order"] and first["tries"] == again["tries"]
        rng = jsnum.mulberry32(jsnum.seed_for(jsnum.seed_for(jsnum.seed_for(jsnum.seed_for(
            SEED, "m5_people"), CLUTTER), item["id"]), "order"))
        expected = sorted(names)
        for i in range(len(expected) - 1, 0, -1):
            j = jsnum.integer(rng, 0, i + 1)
            expected[i], expected[j] = expected[j], expected[i]
        assert first["order"] == expected
        tried = list(dict.fromkeys(t["model"] for t in first["tries"]))
        assert tried == first["order"][:len(tried)]
        assert first["model"] == (None if first["fallback"] else tried[-1])
        orders.add(tuple(first["order"]))
        other = PV.fit_item(item, side, {**SEEDS, "clutter": CLUTTER + 1}, chars)
        orders.add(tuple(other["order"]))
    assert len(orders) > 1


# ------------------------------------------------------------------------------------------- the added gear

GEAR_CASE = 11                                 # the worker of the gear tests
HEAD_SHIFT = (-0.006, 0.015, 0.0)              # m: the bare figure's head, 6 mm back and 15 mm to the left
SHOULDER_SHIFT = (0.004, 0.0, -0.010)          # m: its shoulders (each arm), 4 mm forward and 10 mm down


def gear_of(item, side) -> dict:
    """{part: [(key, item-frame Mesh)]} of M3's figure of a worker (figures.figure): "helmet" its shell and brim and
    "vest" its vest and its two bands, under the keys of the worker's spec and figures' band key."""
    models = {m.key: m.mesh for m in F.figure(item, side, SEED, CLUTTER)}
    keys = {"helmet": (side.spec["helmet"],), "vest": (side.spec["vest"], "worker_vest_band")}
    return {part: [(key, models[key]) for key in keys[part]] for part in ("helmet", "vest")}


def world_points(prim) -> np.ndarray:
    """The world points (float64 of the float32) of a Mesh prim of a composed stage."""
    m = np.array(UsdGeom.Mesh(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    return np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), np.float64) @ m[:3, :3] + m[3, :3]


def test_added_gear_sits_at_the_posed_joints(tmp_path):
    # design 5.9: a model stated to lack M3's helmet and vest gets them as separate meshes of M5's own. The bare
    # figure has no helmet, its head 6 mm back and 15 mm to the left and its shoulders 4 mm forward and 10 mm down.
    # Its scale puts its top (the crown marker's tip) CROWN_GAP under the box top, where M3's crown lies; M3's helmet
    # moves across the floor until its axis (the crown target's u and v) passes through the posed head joint, its top
    # kept at the box top; M3's vest and bands move by the posed shoulders' midpoint less the target shoulders' (M3's
    # neck); every point, the gear's included, keeps within BOX_TOL_M of the box. The layer defines the gear beside
    # the person: copies of the item's site meshes moved by the offsets in the world, labelled worker with id + 1 in
    # path_value, bound to the site's materials, with their faces, normals and st, visible and equal in the inset and
    # the flat stage, and the layer holds no other geometry
    item, side, zb = worker(GEAR_CASE)
    box = M.item_bounds(side)
    s_ = side.sizes["H"] - GAP
    shift = {"Head": HEAD_SHIFT, "L_UpArm": SHOULDER_SHIFT, "R_UpArm": SHOULDER_SHIFT}
    bare = character_of(tmp_path / "people", "bare", side.sizes, adds=("vest", "helmet"), helmet=False, shift=shift)
    assert bare["adds"] == ["helmet", "vest"]
    fit = PV.fit_item(item, side, SEEDS, [bare])
    assert fit["fallback"] is False and fit["shrink"] == [1.0, 1.0] and fit["adds"] == ["helmet", "vest"]
    assert fit["excess_m"] <= PV.BOX_TOL_M and P.json_bytes(fit)
    sz = (box[5] - GAP - box[4]) / (K * (s_ + 5e-4))        # the crown marker's tip at the box top less CROWN_GAP
    head = K * sz * np.array(HEAD_SHIFT[:2])
    neck = np.array([0.0, 0.0, R["shoulder"] * s_])          # the target shoulders' midpoint
    shoulders = K * sz * (neck + np.array(SHOULDER_SHIFT)) + np.array([0.0, 0.0, box[4]])
    expected = {"helmet": np.array([head[0], head[1], 0.0]), "vest": shoulders - neck}
    gear = gear_of(item, side)
    keys = [(part, key) for part in ("helmet", "vest") for key, _ in gear[part]]
    assert [(g["part"], g["key"]) for g in fit["gear"]] == keys
    for g in fit["gear"]:
        assert np.abs(np.array(g["offset"]) - expected[g["part"]]).max() <= 1e-5, (g["part"], g["offset"])
    _, joints = targets(item, side)
    posed = PV.pose(bare, joints, box)
    body = np.concatenate(list(posed["points"].values()))
    added = {part: [mesh.points + expected[part] for _, mesh in gear[part]] for part in gear}
    assert M.box_excess(np.concatenate([body] + added["helmet"] + added["vest"]), side) <= PV.BOX_TOL_M
    assert abs(max(p[:, 2].max() for p in added["helmet"]) - box[5]) <= 0.001
    assert abs(body[:, 2].max() - (box[5] - GAP)) <= 0.001
    built = draw_files(tmp_path / "draw", [(item, side, zb)])
    out = tmp_path / "layers" / "people.usda"
    record = PV.write_layer(str(out), built, [fit])
    item_path = SU.item_path("browser", "worker", item["id"])
    gear_path = f"{SU.GROUP_PATHS['browser']}/worker/Gear_{item['id']:05d}"
    names = [f"{gear_path}/{key}_v1" for _, key in keys]
    entry = record["people"][0]
    assert entry["gear"] == names and entry["meshes"][-len(names):] == names and record["hidden"] == [item_path]
    assert {n: record["path_value"][n] for n in names} == {n: item["id"] + 1 for n in names}
    assert record["counts"]["gear"] == len(names) and P.json_bytes(record)
    site = Usd.Stage.Open(built["site"]["usd"])
    seen = {}
    for flavour in ("inset", "flat"):
        stage = composed(out, built[flavour]["usd"])
        assert UsdGeom.Imageable(stage.GetPrimAtPath(item_path)).ComputeVisibility() == UsdGeom.Tokens.invisible
        for (part, key), name in zip(keys, names):
            prim, source = stage.GetPrimAtPath(name), site.GetPrimAtPath(f"{item_path}/{key}_v1")
            assert prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible
            assert U.class_label(prim) == ["worker"] and semantic_marks(prim.GetParent()) == []
            points = world_points(prim)
            mesh = dict(gear[part])[key]
            assert np.abs(points - world_of(mesh.points + expected[part], side, zb)).max() <= 1e-4, name
            assert (prim.GetRelationship("material:binding").GetTargets()
                    == source.GetRelationship("material:binding").GetTargets())
            for attr in ("faceVertexIndices", "normals", "primvars:st"):
                assert np.array_equal(np.asarray(prim.GetAttribute(attr).Get()),
                                      np.asarray(source.GetAttribute(attr).Get())), (name, attr)
            seen.setdefault(name, []).append(points)
    assert sorted(seen) == sorted(names) and all(np.array_equal(a, b) for a, b in seen.values())
    layer = Sdf.Layer.FindOrOpen(str(out))
    properties = []
    layer.Traverse(Sdf.Path.absoluteRootPath,
                   lambda path: properties.append(path) if path.IsPropertyPath() else None)
    assert {str(p.GetPrimPath()) for p in properties if p.name in GEOMETRY} == set(names)


def test_added_gear_counts_in_the_box_check(tmp_path):
    # the box check takes the added gear's points with the model's: a bare figure whose head stands 70 mm ahead of its
    # ankles fits when it is stated to wear its own helmet, and falls back when M3's helmet is added, whose brim
    # reaches the box front over M3's head and moves 70 mm ahead with the head joint (63 mm at SHRINK's least, past
    # the user's 5 cm of 13 Dec 2026; the head stood 20 mm ahead under the former 1 mm)
    item, side, _ = worker(GEAR_CASE)
    ahead = {"Head": (0.07, 0.0, 0.0)}
    own = character_of(tmp_path / "people", "own", side.sizes, adds=(), helmet=False, shift=ahead)
    added = character_of(tmp_path / "people", "added", side.sizes, adds=("helmet",), helmet=False, shift=ahead)
    fit_own, fit_added = (PV.fit_item(item, side, SEEDS, [c]) for c in (own, added))
    assert fit_own["fallback"] is False and fit_own["gear"] == [] and fit_own["adds"] == []
    assert fit_added["fallback"] is True and fit_added["gear"] is None and fit_added["excess_m"] > PV.BOX_TOL_M
    assert fit_added["tries"][-1]["shrink"][0] == PV.SHRINK[0]
    assert fit_added["excess_m"] == pytest.approx(PV.SHRINK[0] * ahead["Head"][0], abs=0.001)


def test_gear_is_stated_before_a_fit(tmp_path):
    # which of M3's helmet and vest the layer adds is stated at intake (adds), never read from the model's names: a
    # record without the statement is refused by pose and fit_item, and so is a statement of another part, of a part
    # twice or a str; the added helmet needs a head joint (HEAD_STEMS) for its axis, the vest alone does not; a model
    # stated to wear both gets no gear, and its layer defines nothing beside the person
    item, side, zb = worker(GEAR_CASE)
    info = write_character(tmp_path / "people", "plain", side.sizes)
    unstated = PV.intake(info["dir"], "plain")
    assert unstated["adds"] is None and P.json_bytes(unstated)
    _, joints = targets(item, side)
    with pytest.raises(ValueError, match="adds"):
        PV.pose(unstated, joints, M.item_bounds(side))
    with pytest.raises(ValueError, match="adds"):
        PV.fit_item(item, side, SEEDS, [unstated])
    for adds, word in ((("helmet", "boots"), "boots"), (("vest", "vest"), "twice"), ("helmet", "str")):
        with pytest.raises(ValueError, match=word):
            PV.intake(info["dir"], "plain", adds=adds)
    skull = write_character(tmp_path / "people", "skull", side.sizes, helmet=False, rename={"Head": "Skull"})
    with pytest.raises(ValueError, match="head joint"):
        PV.intake(skull["dir"], "skull", adds=("helmet",))
    vest_only = PV.fit_item(item, side, SEEDS, [PV.intake(skull["dir"], "skull", adds=("vest",))])
    assert vest_only["fallback"] is False
    assert [(g["part"], g["key"]) for g in vest_only["gear"]] == [("vest", side.spec["vest"]),
                                                                  ("vest", "worker_vest_band")]
    wears = PV.fit_item(item, side, SEEDS, [PV.intake(info["dir"], "plain", adds=())])
    assert wears["fallback"] is False and wears["gear"] == [] and wears["adds"] == []
    built = draw_files(tmp_path / "draw", [(item, side, zb)])
    out = tmp_path / "layers" / "people.usda"
    record = PV.write_layer(str(out), built, [wears])
    assert not composed(out, built["inset"]["usd"]).GetPrimAtPath(wears["gear_path"])
    assert record["people"][0]["gear"] == [] and record["counts"]["gear"] == 0


# ------------------------------------------------------------------------------------------- the user's 5 cm

STRAIGHT = ("hip_l", "hip_r", "ankle_l", "ankle_r")     # targets at u 0: a belly's front lies at the belly's depth


def test_box_tolerance_is_the_users():
    # the user's decision of 13 Dec 2026 (M5 Task 21): a skinned point, or a point of the added gear, may
    # lie 0.05 m outside its item's box (0.001 m before); the share under which a fit rate goes to the user stays 0.8
    assert PV.BOX_TOL_M == 0.05
    assert PV.FIT_REPORT_BELOW == 0.8


def test_fit_accepts_an_excess_within_5_cm(tmp_path):
    # a figure whose belly lies 3 cm beyond its box's front fits as it is: its first pose, with the depth and width
    # factors (1, 1), is kept, and the fit records its excess, 3 cm, the box excess of that pose's points (under the
    # former 1 mm it fell back, 8.6 mm out at SHRINK's least); its top still meets the box top and its soles the box
    # bottom (the pose's height scale, not the tolerance). The worker's standing targets put its hips and ankles at
    # u 0, and its spine keeps its rest rotation, so the belly's front lies at the belly's depth.
    item, side, _ = worker(3)
    box = M.item_bounds(side)
    _, joints = targets(item, side)
    assert [joints[key][0] for key in STRAIGHT] == pytest.approx([0.0] * 4, abs=1e-12)
    character = character_of(tmp_path / "people", "belly", side.sizes, belly=box[1] + 0.03)
    fit = PV.fit_item(item, side, SEEDS, [character])
    assert fit["fallback"] is False and fit["model"] == "belly" and fit["shrink"] == [1.0, 1.0]
    assert [t["shrink"] for t in fit["tries"]] == [[1.0, 1.0]] and P.json_bytes(fit)
    assert fit["excess_m"] == fit["tries"][0]["excess_m"] == pytest.approx(0.03, abs=1e-6)
    assert fit["scale"] == pytest.approx([1 / K] * 3, abs=1e-6)
    posed = PV.pose(character, joints, box)
    points = np.concatenate(list(posed["points"].values()))
    assert M.box_excess(points, side) == pytest.approx(fit["excess_m"], abs=1e-12)
    assert abs(points[:, 2].max() - box[5]) <= 0.001 and abs(points[:, 2].min() - box[4]) <= 0.001


def test_fit_falls_back_beyond_5_cm(tmp_path):
    # a model more than 5 cm outside its box at SHRINK's least depth factor falls back: the item keeps M3's figure and
    # the fit records the least excess of its tries. A belly 6 cm beyond the box's front at the factor 0.9 (8.7 cm at
    # 1) falls back after two tries, while the same figure with its belly 4 cm beyond at 0.9 (6.5 cm at 1) fits at
    # that factor with its 4 cm recorded, so the fallback comes from the 5 cm and not from the shrink's floor
    item, side, _ = worker(3)
    box = M.item_bounds(side)
    _, joints = targets(item, side)
    assert [joints[key][0] for key in STRAIGHT] == pytest.approx([0.0] * 4, abs=1e-12)
    least = PV.SHRINK[0]
    for name, out, fits in (("beyond", 0.06, False), ("within", 0.04, True)):
        character = character_of(tmp_path / "people", name, side.sizes, belly=(box[1] + out) / least)
        fit = PV.fit_item(item, side, SEEDS, [character])
        assert [t["shrink"] for t in fit["tries"]] == [[1.0, 1.0], [least, 1.0]], name
        assert fit["tries"][0]["excess_m"] == pytest.approx((box[1] + out) / least - box[1], abs=1e-6), name
        assert fit["excess_m"] == fit["tries"][1]["excess_m"] == pytest.approx(out, abs=1e-6), name
        assert fit["fallback"] is (not fits) and fit["model"] == (name if fits else None), name
        assert fit["shrink"] == ([least, 1.0] if fits else None) and P.json_bytes(fit), name


# ------------------------------------------------------------------------------------------- beyond the brief

def test_code_files_are_the_import_closure():
    assert len(PV.CODE_FILES) == len(set(PV.CODE_FILES))
    assert set(PV.CODE_FILES) == import_closure("people_var.py")
    # BOX_TOL_M: the user's 5 cm of 13 Dec 2026, 0.001 before
    assert (PV.BOX_TOL_M, PV.SHRINK, PV.FIT_REPORT_BELOW) == (0.05, (0.9, 1.0), 0.8)


PLAN, FIT_DRAW = "aksam1212", "c040_d02"
BUILT_SITE = f"{P.ISX_OUT}/m5/stages/gercekci-v2/{FIT_DRAW}/site/site.json"
PLAN_FILE = os.path.join(P.PROJECT, "work", "out", "samedata", "plans", PLAN + ".json")


@NEEDS_SCENE
@pytest.mark.skipif(not (os.path.isfile(PLAN_FILE) and os.path.isfile(BUILT_SITE)), reason="plan or build missing")
def test_fit_rate_counts_the_plan_workers(tmp_path):
    # fit_rate over one draw of the plan fits every browser worker of that draw (the build's site.json lists them; the
    # added worker_low items are never drawn) and counts the rate and whether it goes to the user
    plan, sha256 = m5_stages.read_plan(PLAN)
    _, side, _ = worker(0)
    character = character_of(tmp_path / "people", "slim", side.sizes)
    with pytest.raises(ValueError, match="adds"):          # a character whose gear is not stated is refused
        PV.fit_rate(PLAN, [{**character, "adds": None}], draws=(FIT_DRAW,))
    result = PV.fit_rate(PLAN, [character], draws=(FIT_DRAW,))
    assert [c["adds"] for c in result["characters"]] == [[]]
    site = P.read_json(BUILT_SITE)
    expected = [it["id"] for it in site["items"] if it["group"] == "browser" and it["kind"] == "worker"]
    assert [(r["draw"], r["item"]) for r in result["items"]] == [(FIT_DRAW, i) for i in expected]
    assert result["plan"] == PLAN and result["plan_sha256"] == sha256 and result["total"] == len(expected)
    fitted = sum(not r["fallback"] for r in result["items"])
    assert (result["fitted"], result["fallback"]) == (fitted, len(expected) - fitted)
    assert result["rate"] == pytest.approx(fitted / len(expected))
    assert result["goes_to_user"] == (result["rate"] < PV.FIT_REPORT_BELOW) and result["box_tol_m"] == PV.BOX_TOL_M
    for r in result["items"]:
        assert (r["model"] is None) == r["fallback"] and (r["excess_m"] <= PV.BOX_TOL_M) == (not r["fallback"])
